"""Competitor adapters, value-substitution GT, deletion comprehensiveness, and D0 DummyAllDomain.

Implements `protocols/E6-main-comparison-2026-12-07.md` §§1, 2.2, 4, 5.6 (ADR-041):
- `evaluate_competitor_gt_sub`: identical non-circular value-substitution ground truth
  (`evaluate_value_substitution_gt`) on ANY competitor's own decision function.
- `evaluate_comprehensiveness_deletion`: unified canonical ERASER deletion comprehensiveness
  using `fragment_state` + `ablate_state(..., method="delete")`.
- `run_dummy_all_domain`: mandatory 0-CU blind domain baseline (`D0`, Edit #1).
- `build_jeff_direct_messages` / `compute_letter_token_ids` / `probs_from_letter_logits` /
  `JeffSchemeAdapter`: exact permissive Apache-2.0/MIT reproduction of Jeff 1.1 (`arXiv:2610.17205v2`,
  `j-geuter/Jeff@73b01cf1`) for `C2` (`Qwen/Qwen3.5-9B@c2022362`) and `C2b`
  (`google/gemma-4-12B-it@43c9d014`), strictly aligning `p_fast` decision & GT (`mix=False`,
  `batch=1`) while logging diagnostic `p_mix`.
- `OpenDeciderAdapter`: exact "as is" wrapper for `Minerva-Laboratories/OpenDecider@fb013ff6`
  (`checkpoints/opendecider-9b`, `OPENDECIDER_STATE_CACHE_MB=0`, `batch=1`, `none=False`,
  `Explainer.explain(n_samples=1, k_evidence=3, min_faithfulness=0.0)`).
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Callable

from mneme_d1.experiments.attribution.score_e2 import matcher_matches_factor
from mneme_d1.experiments.benchmark.build_e3_suite import build_substituted_state
from mneme_d1.experiments.benchmark.verify_test_health_blind import evaluate_value_substitution_gt
from mneme_d1.experiments.main_comparison.splits import compute_disputed_from_probs
from mneme_d1.measure.fragments import Fragment, ablate_state, fragment_state
from mneme_d1.measure.metrics import total_variation

# Exact verbatim strings from `j-geuter/Jeff@73b01cf1` (`src/jeff/prompting.py`, `reasoning.py`)
JEFF_PROMPT_VERSION: str = "direct-options-v1"
JEFF_DIRECT_SYSTEM: str = (
    "Apply the supplied criterion to the supplied evidence. "
    "Choose exactly one listed option. "
    "Respond with only its uppercase letter, with no explanation or reasoning."
)
JEFF_OPENER: str = "Let me check the deciding facts first.\n"
JEFF_SUFFIX: str = "\n\nFinal answer:"
JEFF_MAX_NEW_TOKENS: int = 512

# Pinned permissive model SHAs verified in `reports/E0-licenses-2026-12-04.md` (2026-12-07)
OPENDECIDER_GIT_URL: str = "https://github.com/Minerva-Laboratories/OpenDecider.git"
OPENDECIDER_GIT_SHA: str = "fb013ff6d33bc7fb156965e1e775f004e16534ce"
QWEN35_9B_REPO: str = "Qwen/Qwen3.5-9B"
QWEN35_9B_REV: str = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
GEMMA4_12B_REPO: str = "google/gemma-4-12B-it"
GEMMA4_12B_REV: str = "43c9d014b231474fa7212dbb48a762566c2b255d"

# Type of a deterministic single-case probability predictor:
# predict_probs_fn(state, questions, primary_qid) -> dict[option_key, float]
PredictProbsFn = Callable[[dict[str, Any] | str, dict[str, Any], str], dict[str, float]]


def fragment_as_factor_dict(frag: Fragment) -> dict[str, Any]:
    """Convert `Fragment` into the dict shape expected by `matcher_matches_factor`."""
    return {
        "id": frag.id,
        "key": frag.key,
        "group_id": frag.group_id,
        "span": frag.raw_text,
        "kind": frag.kind,
    }


def match_fragment_ids_to_specs(
    fragments: list[Fragment],
    matchers: list[dict[str, Any]],
) -> list[str]:
    """Return sorted-in-input-order fragment IDs matching any matcher in `matchers`."""
    out: list[str] = []
    seen: set[str] = set()
    for frag in fragments:
        fdict = fragment_as_factor_dict(frag)
        if any(matcher_matches_factor(fdict, m) for m in matchers):
            if frag.id not in seen:
                seen.add(frag.id)
                out.append(frag.id)
    return out


def run_dummy_all_domain(
    cases: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Mandatory 0-CU blind domain baseline (`D0 DummyAllDomain`, Edit #1).

    Never queries any decision model: cites every planted domain fragment (`planted_specs`)
    and 0 UI-inert fragments (`inert_matchers`). On `S6_EMPTY noise_only` (`planted_specs=[]`),
    cites `[]`.
    """
    rows: list[dict[str, Any]] = []
    for case in cases:
        frags = fragment_state(case["state"])
        planted_matchers = [ps["matcher"] for ps in (case.get("planted_specs") or [])]
        cited_ids = match_fragment_ids_to_specs(frags, planted_matchers)
        rows.append(
            {
                "case_id": case["case_id"],
                "lang": case["lang"],
                "trap_family": case["trap_family"],
                "system": "D0_dummy_all_domain",
                "cited_ids": cited_ids,
                "explanation_text": "",
                "wall_ms": 0.0,
            }
        )
    return rows


def evaluate_competitor_gt_sub(
    case: dict[str, Any],
    predict_probs_fn: PredictProbsFn,
    *,
    base_ans: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run non-circular value-substitution GT on a competitor's own decision model.

    Uses the EXACT same `build_substituted_state` + `evaluate_value_substitution_gt`
    formula as `mneme-d1` (`protocols/E3-benchmark-2026-12-05.md` §3.2 & E6 §4).
    Returns `(base_ans_dict, gt_sub_dict)`.
    """
    questions = case["questions"]
    qid = case["primary_qid"]

    if base_ans is None:
        base_probs = predict_probs_fn(case["state"], questions, qid)
        base_ans = compute_disputed_from_probs(base_probs)

    specs = case.get("planted_specs") or []
    k_n = len(specs)
    if k_n == 0:
        gt_sub = evaluate_value_substitution_gt(case, base_ans, [], None)
        return base_ans, gt_sub

    sub_solo_answers: list[dict[str, Any]] = []
    for idx in range(k_n):
        sub_state = build_substituted_state(case, [idx])
        probs_k = predict_probs_fn(sub_state, questions, qid)
        sub_solo_answers.append(compute_disputed_from_probs(probs_k))

    if k_n >= 2:
        sub_all_state = build_substituted_state(case, list(range(k_n)))
        probs_all = predict_probs_fn(sub_all_state, questions, qid)
        sub_all_answer: dict[str, Any] | None = compute_disputed_from_probs(probs_all)
    else:
        sub_all_answer = sub_solo_answers[0]

    gt_sub = evaluate_value_substitution_gt(case, base_ans, sub_solo_answers, sub_all_answer)
    return base_ans, gt_sub


def evaluate_comprehensiveness_deletion(
    case: dict[str, Any],
    base_ans: dict[str, Any],
    cited_ids: list[str],
    predict_probs_fn: PredictProbsFn,
) -> dict[str, Any]:
    """Compute canonical ERASER deletion comprehensiveness for `cited_ids` on `predict_probs_fn`.

    Protocol E6 §5.6: if `cited_ids` is empty -> `comprehensiveness = 0.0`, `argmax_flip = False`.
    """
    chosen = str(base_ans["argmax"])
    p_base = float(base_ans["probs"][chosen])
    valid_frags = fragment_state(case["state"])
    valid_id_set = {f.id for f in valid_frags}
    remove_set = {fid for fid in cited_ids if fid in valid_id_set}

    if not remove_set:
        return {
            "n_cited": 0,
            "comprehensiveness": 0.0,
            "argmax_flip": False,
            "tv": 0.0,
            "base_argmax": chosen,
            "ablated_argmax": chosen,
            "base_prob_chosen": p_base,
            "ablated_prob_chosen": p_base,
        }

    ablated_state = ablate_state(
        case["state"],
        valid_frags,
        remove_set,
        method="delete",
        lang=str(case.get("lang", "en")),
    )
    abl_probs = predict_probs_fn(ablated_state, case["questions"], case["primary_qid"])
    abl_ans = compute_disputed_from_probs(abl_probs)
    p_abl = float(abl_ans["probs"].get(chosen, 0.0))
    return {
        "n_cited": len(remove_set),
        "comprehensiveness": float(p_base - p_abl),
        "argmax_flip": str(abl_ans["argmax"]) != chosen,
        "tv": float(total_variation(base_ans["probs"], abl_ans["probs"])),
        "base_argmax": chosen,
        "ablated_argmax": str(abl_ans["argmax"]),
        "base_prob_chosen": p_base,
        "ablated_prob_chosen": p_abl,
    }


# ---------------------------------------------------------------------------
# Jeff 1.1 zero-shot permissive scheme (`C2` Qwen3.5-9B & `C2b` Gemma-4-12B)
# ---------------------------------------------------------------------------

def build_jeff_direct_messages(
    state: dict[str, Any] | str,
    question_spec: dict[str, Any],
) -> tuple[list[dict[str, str]], list[tuple[str, str]]]:
    """Build exact `j-geuter/Jeff@73b01cf1` `direct-options-v1` messages + `(letter, opt_key)` map."""
    criteria = question_spec.get("criteria")
    if not isinstance(criteria, dict) or not criteria:
        raise ValueError(f"Expected choice criteria dict, got: {criteria!r}")

    letter_map: list[tuple[str, str]] = []
    options_payload: list[dict[str, str]] = []
    for idx, (opt_key, desc) in enumerate(criteria.items()):
        letter = chr(ord("A") + idx)
        letter_map.append((letter, str(opt_key)))
        options_payload.append({"letter": letter, "description": f"{opt_key}: {desc}"})

    user_obj = {
        "evidence": state,
        "criterion": str(question_spec.get("instructions", "")),
        "options": options_payload,
    }
    messages = [
        {"role": "system", "content": JEFF_DIRECT_SYSTEM},
        {"role": "user", "content": json.dumps(user_obj, ensure_ascii=False)},
    ]
    return messages, letter_map


def render_chat_prompt_compat(
    tokenizer: Any,
    messages: list[dict[str, str]],
) -> str:
    """Apply tokenizer chat template with `enable_thinking=False` (fallback gracefully if unsupported)."""
    try:
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
    except TypeError:
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        )


def compute_letter_token_ids(
    tokenizer: Any,
    letters: list[str],
) -> dict[str, list[int]]:
    """Find single-token IDs for each uppercase letter (with & without leading space, per Jeff)."""
    out: dict[str, list[int]] = {}
    for letter in letters:
        ids: list[int] = []
        for variant in (letter, f" {letter}"):
            toks = tokenizer.encode(variant, add_special_tokens=False)
            if len(toks) == 1 and toks[0] not in ids:
                ids.append(int(toks[0]))
        if not ids:
            # Fallback to last token if tokenizer prefixes a control token
            toks = tokenizer.encode(letter, add_special_tokens=False)
            if toks:
                ids.append(int(toks[-1]))
        if not ids:
            raise ValueError(f"Could not find token ID for option letter {letter!r}")
        out[letter] = ids
    return out


def probs_from_letter_logits(
    last_logits: Any,
    letter_map: list[tuple[str, str]],
    letter_token_ids: dict[str, list[int]],
) -> dict[str, float]:
    """Compute exact `predict_letters` softmax over per-letter logsumexp logits."""
    scores: list[tuple[str, float]] = []
    for letter, opt_key in letter_map:
        tids = letter_token_ids[letter]
        vals = [float(last_logits[tid]) for tid in tids]
        m = max(vals)
        lse = m + math.log(sum(math.exp(v - m) for v in vals))
        scores.append((opt_key, lse))

    max_s = max(s for _, s in scores)
    exps = [(k, math.exp(s - max_s)) for k, s in scores]
    denom = sum(v for _, v in exps)
    return {k: float(v / denom) for k, v in exps}


def geometric_mix_probs(
    p_fast: dict[str, float],
    p_reason: dict[str, float],
    eps: float = 1e-12,
) -> dict[str, float]:
    """Exact Jeff 1.1 `mix=True` geometric mean of `p_fast` and post-CoT `p_reason`."""
    keys = list(p_fast.keys())
    raw = {
        k: math.sqrt(max(eps, float(p_fast[k])) * max(eps, float(p_reason.get(k, eps))))
        for k in keys
    }
    s = sum(raw.values())
    return {k: float(v / s) for k, v in raw.items()}


def clean_jeff_cot_text(raw_gen: str) -> str:
    """Clean Jeff greedy CoT text, trimming any trailing `Final answer:` marker cleanly."""
    text = raw_gen.strip()
    idx = text.find("Final answer:")
    if idx != -1:
        text = text[:idx].strip()
    return text


class JeffSchemeAdapter:
    """Permissive Apache-2.0 Jeff 1.1 zero-shot scheme runner (`C2` Qwen3.5-9B / `C2b` Gemma-4-12B)."""

    def __init__(
        self,
        model_repo: str,
        revision: str,
        *,
        device: str = "cuda:0",
    ) -> None:
        import torch
        import transformers
        from transformers import AutoTokenizer

        self.model_repo = model_repo
        self.revision = revision
        self.device = device
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_repo,
                revision=revision,
                trust_remote_code=False,
            )
        except Exception:
            proc = transformers.AutoProcessor.from_pretrained(
                model_repo,
                revision=revision,
                trust_remote_code=False,
            )
            self.tokenizer = getattr(proc, "tokenizer", proc)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        loaded_model = None
        last_exc: Exception | None = None
        for cls_name in ("AutoModelForCausalLM", "AutoModelForImageTextToText", "AutoModelForMultimodalLM"):
            cls = getattr(transformers, cls_name, None)
            if cls is None:
                continue
            try:
                try:
                    loaded_model = cls.from_pretrained(
                        model_repo,
                        revision=revision,
                        dtype=torch.bfloat16,
                        device_map={"": device},
                        trust_remote_code=False,
                    )
                except TypeError:
                    loaded_model = cls.from_pretrained(
                        model_repo,
                        revision=revision,
                        torch_dtype=torch.bfloat16,
                        device_map={"": device},
                        trust_remote_code=False,
                    )
                break
            except Exception as exc:
                last_exc = exc
                continue
        if loaded_model is None:
            raise RuntimeError(f"Failed to load {model_repo}@{revision}: {last_exc}") from last_exc
        self.model = loaded_model
        self.model.eval()
        self._letter_ids = compute_letter_token_ids(
            self.tokenizer, [chr(ord("A") + i) for i in range(16)]
        )

    def _forward_letter_probs(
        self,
        prompt_text: str,
        letter_map: list[tuple[str, str]],
    ) -> dict[str, float]:
        import torch

        enc = self.tokenizer(
            prompt_text,
            return_tensors="pt",
            add_special_tokens=False,
            truncation=True,
            max_length=8192,
        )
        input_ids = enc["input_ids"].to(self.device)
        with torch.inference_mode():
            out = self.model(input_ids=input_ids, use_cache=False)
            last_logits = out.logits[0, -1, :].float().cpu()
        return probs_from_letter_logits(last_logits, letter_map, self._letter_ids)

    def predict_probs(
        self,
        state: dict[str, Any] | str,
        questions: dict[str, Any],
        primary_qid: str,
    ) -> dict[str, float]:
        """Deterministic 1-pass `direct-options-v1` `p_fast` (`batch=1`, `mix=False`)."""
        messages, letter_map = build_jeff_direct_messages(state, questions[primary_qid])
        prompt_text = render_chat_prompt_compat(self.tokenizer, messages)
        return self._forward_letter_probs(prompt_text, letter_map)

    def score_post_cot_mix(
        self,
        state: dict[str, Any] | str,
        questions: dict[str, Any],
        primary_qid: str,
        cot_text: str,
        p_fast: dict[str, float],
    ) -> tuple[dict[str, float], dict[str, float]]:
        """Compute diagnostic `p_reason` and `p_mix` from `prompt + opener + cot + suffix`."""
        messages, letter_map = build_jeff_direct_messages(state, questions[primary_qid])
        prompt_text = render_chat_prompt_compat(self.tokenizer, messages)
        full_text = f"{prompt_text}{JEFF_OPENER}{cot_text}{JEFF_SUFFIX}"
        p_reason = self._forward_letter_probs(full_text, letter_map)
        p_mix = geometric_mix_probs(p_fast, p_reason)
        return p_reason, p_mix

    def build_cot_prompt(
        self,
        state: dict[str, Any] | str,
        questions: dict[str, Any],
        primary_qid: str,
    ) -> str:
        messages, _ = build_jeff_direct_messages(state, questions[primary_qid])
        prompt_text = render_chat_prompt_compat(self.tokenizer, messages)
        return f"{prompt_text}{JEFF_OPENER}"

    def generate_cot_batch_torch(
        self,
        prompts: list[str],
        *,
        batch_size: int = 8,
        max_new_tokens: int = JEFF_MAX_NEW_TOKENS,
    ) -> list[tuple[str, float]]:
        """Fallback batched greedy PyTorch generation if vLLM is not used for CoT."""
        import torch

        orig_padding_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"
        results: list[tuple[str, float]] = []
        try:
            for start in range(0, len(prompts), batch_size):
                chunk = prompts[start : start + batch_size]
                t0 = time.perf_counter()
                enc = self.tokenizer(
                    chunk,
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=False,
                    truncation=True,
                    max_length=7680,
                )
                input_ids = enc["input_ids"].to(self.device)
                attn_mask = enc["attention_mask"].to(self.device)
                in_len = input_ids.shape[1]
                with torch.inference_mode():
                    gen_ids = self.model.generate(
                        input_ids=input_ids,
                        attention_mask=attn_mask,
                        do_sample=False,
                        max_new_tokens=max_new_tokens,
                        pad_token_id=self.tokenizer.pad_token_id,
                    )
                dt_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(chunk))
                for row_i in range(len(chunk)):
                    raw = self.tokenizer.decode(gen_ids[row_i, in_len:], skip_special_tokens=True)
                    results.append((clean_jeff_cot_text(raw), dt_ms))
        finally:
            self.tokenizer.padding_side = orig_padding_side
        return results

    def unload(self) -> None:
        import gc
        import torch

        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# OpenDecider-9B (`C1`, Minerva Laboratories, Apache-2.0)
# ---------------------------------------------------------------------------

def build_opendecider_request(
    state: dict[str, Any] | str,
    questions: dict[str, Any],
    primary_qid: str,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Build exact `Minerva-Laboratories/OpenDecider` request dict (`OptionSpec` + `none=False`)."""
    qspec = questions[primary_qid]
    criteria = qspec["criteria"]
    opt_specs: list[dict[str, str]] = []
    str_to_key: dict[str, str] = {}
    for k, desc in criteria.items():
        ks = str(k)
        ds = str(desc)
        opt_specs.append({"name": ks, "description": ds})
        str_to_key[f"{ks}: {ds}"] = ks

    req = {
        "state": state,
        "questions": {
            primary_qid: {
                "type": "choice",
                "prompt": str(qspec.get("instructions", "")),
                "options": opt_specs,
                "none": False,
            }
        },
    }
    return req, str_to_key


def map_opendecider_probs(
    raw_probs: Any,
    str_to_key: dict[str, str],
) -> dict[str, float]:
    """Normalize OpenDecider answer probabilities back to exact E3 option keys."""
    if isinstance(raw_probs, dict):
        mapped: dict[str, float] = {}
        for opt_s, key in str_to_key.items():
            if opt_s in raw_probs:
                mapped[key] = float(raw_probs[opt_s])
            elif key in raw_probs:
                mapped[key] = float(raw_probs[key])
            else:
                # Match by prefix "<key>:" if OpenDecider trimmed/normalized whitespace
                found = 0.0
                for rk, rv in raw_probs.items():
                    if str(rk).strip().startswith(f"{key}:") or str(rk).strip() == key:
                        found = float(rv)
                        break
                mapped[key] = found
        return mapped
    if isinstance(raw_probs, (list, tuple)) and len(raw_probs) == len(str_to_key):
        return {key: float(val) for key, val in zip(str_to_key.values(), raw_probs)}
    raise ValueError(f"Unexpected OpenDecider probs shape: {type(raw_probs)} {raw_probs!r}")


class OpenDeciderAdapter:
    """Exact 'as is' wrapper around `Minerva-Laboratories/OpenDecider@fb013ff6` (`C1`)."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        k_evidence: int = 3,
        n_samples: int = 1,
        min_faithfulness: float = 0.0,
    ) -> None:
        # Mandatory cache disable to remove 0.007-0.026 int8 prefix-cache drift
        os.environ["OPENDECIDER_STATE_CACHE_MB"] = "0"
        from opendecider.explain import Explainer
        from opendecider.hub import load_decider

        self.checkpoint_path = str(checkpoint_path)
        self.k_evidence = k_evidence
        self.n_samples = n_samples
        self.min_faithfulness = min_faithfulness
        self.decider = load_decider(self.checkpoint_path)
        self.explainer = Explainer(self.decider)

    def predict_probs(
        self,
        state: dict[str, Any] | str,
        questions: dict[str, Any],
        primary_qid: str,
    ) -> dict[str, float]:
        """Deterministic `batch=1`, `none=False` decision probabilities on OpenDecider."""
        req, str_to_key = build_opendecider_request(state, questions, primary_qid)
        res = self.decider.decide(req)
        ans = res["answers"][primary_qid] if isinstance(res, dict) else res.answers[primary_qid]
        raw_probs = ans["probs"] if isinstance(ans, dict) else ans.probs
        return map_opendecider_probs(raw_probs, str_to_key)

    def explain_case(
        self,
        state: dict[str, Any] | str,
        questions: dict[str, Any],
        primary_qid: str,
    ) -> dict[str, Any]:
        """Run official `Explainer.explain(...)` matching `opendecider/api.py:251-254` verbatim."""
        from opendecider.schema import ChoiceQ

        req, str_to_key = build_opendecider_request(state, questions, primary_qid)
        cq = ChoiceQ.model_validate(req["questions"][primary_qid])
        q = self.decider._atomic(primary_qid, cq, {})
        names = getattr(q, "names", None) or list(questions[primary_qid]["criteria"].keys())
        t0 = time.perf_counter()
        res = self.explainer.explain(
            state,
            q,
            names,
            n_samples=self.n_samples,
            min_faithfulness=self.min_faithfulness,
            k_evidence=self.k_evidence,
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0

        def _get(obj: Any, key: str, default: Any = None) -> Any:
            if isinstance(obj, dict):
                return obj.get(key, default)
            return getattr(obj, key, default)

        expl_text = str(_get(res, "explanation", "") or "").strip()
        evidence = _get(res, "evidence", []) or []
        faith = _get(res, "faithfulness", None)
        decision = _get(res, "decision", None)
        runner_up = _get(res, "runner_up", None)
        p_dec = _get(res, "p", None)

        ev_clean: list[Any] = []
        for item in evidence:
            if isinstance(item, (str, int, float, bool, dict, list)):
                ev_clean.append(item)
            elif hasattr(item, "model_dump"):
                ev_clean.append(item.model_dump())
            elif hasattr(item, "__dict__"):
                ev_clean.append(dict(item.__dict__))
            else:
                ev_clean.append(str(item))

        return {
            "explanation_text": expl_text,
            "evidence": ev_clean,
            "simulatability_faithfulness": float(faith) if faith is not None else None,
            "explain_decision": str(decision) if decision is not None else None,
            "explain_runner_up": str(runner_up) if runner_up is not None else None,
            "explain_p": float(p_dec) if p_dec is not None else None,
            "wall_ms": float(wall_ms),
        }

    def unload(self) -> None:
        import gc
        import torch

        del self.explainer
        del self.decider
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
