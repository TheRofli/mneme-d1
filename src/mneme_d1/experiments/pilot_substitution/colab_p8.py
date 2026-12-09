"""Pilot P8 GPU runners (executed inside a Colab GPU session).

Two independent phases, each in its own virtualenv/process:

  propose  (vLLM venv)   - an instruct model writes 3 alternative values for EVERY fragment
                           of every disputed case (`raw/proposals.jsonl`).
  verify   (Flide venv)  - `baselabs/elephant-1` on `flide serve --batch-invariant` re-decides the
                           input with one value changed at a time (`raw/verify.jsonl`).

Scoring is done locally on CPU by `score_p8.py`. The runners never see benchmark labels.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

from mneme_d1.experiments.serving.schema import read_jsonl, sha256_file
from mneme_d1.experiments.pilot_substitution.proposer import (
    P8B_FAMILIES,
    P8B_PROMPT_VERSION,
    P8_MAX_NEW_TOKENS,
    P8_PROMPT_VERSION,
    P8_RETRY_MAX_NEW_TOKENS,
    build_messages,
    chunk_fragments,
    parse_proposals,
)
from mneme_d1.experiments.pilot_substitution.substitute import (
    VALUE_FAMILIES,
    SubstitutionError,
    fragment_value_text,
    substitute_fragments,
)
from mneme_d1.measure.fragments import fragment_state

P8_PROPOSER_REPO: str = "Qwen/Qwen3.5-9B"
P8_PROPOSER_REV: str = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
P8_SEED: int = 20261209
P8B_PROPOSER_REPO: str = "google/gemma-4-12B-it"
P8B_PROPOSER_REV: str = "43c9d014b231474fa7212dbb48a762566c2b255d"


def variant_families(variant: str) -> tuple[str, ...]:
    return P8B_FAMILIES if variant == "p8b" else VALUE_FAMILIES
P8_PAIR_TOP_K: int = 4
P8_BASE_PARITY_TOL: float = 2e-6  # stored cards are rounded to 6 decimals
P8_SMOKE_PER_LANG: int = 2


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] [p8] {msg}", flush=True)


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {str(r["case_id"]) for r in read_jsonl(path)}


def select_cases(rows: list[dict[str, Any]], *, smoke: bool) -> list[dict[str, Any]]:
    """Full run: all rows. Smoke: first `P8_SMOKE_PER_LANG` dev cases per language by `case_id`."""
    if not smoke:
        return rows
    picked: list[dict[str, Any]] = []
    seen: dict[str, int] = {}
    for r in sorted(rows, key=lambda x: str(x["case_id"])):
        if r["split"] != "dev":
            continue
        lang = str(r["lang"])
        if seen.get(lang, 0) < P8_SMOKE_PER_LANG:
            picked.append(r)
            seen[lang] = seen.get(lang, 0) + 1
    return picked


# ---------------------------------------------------------------------------
# Phase A: propose alternative values (vLLM)
# ---------------------------------------------------------------------------


def _render_prompt(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    try:
        return str(
            tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        )
    except TypeError:
        return str(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))


def run_propose(
    *,
    inputs_path: Path,
    run_dir: Path,
    smoke: bool,
    model_repo: str,
    revision: str,
    batch_cases: int = 120,
    variant: str = "p8",
) -> dict[str, Any]:
    from vllm import LLM, SamplingParams

    fams = variant_families(variant)
    prompt_version = P8B_PROMPT_VERSION if variant == "p8b" else P8_PROMPT_VERSION
    raw_dir = run_dir / "raw"
    out_path = raw_dir / "proposals.jsonl"
    req_path = raw_dir / "proposer_requests.jsonl"
    rows = select_cases(read_jsonl(inputs_path), smoke=smoke)
    done = _done_ids(out_path)
    todo = [r for r in rows if str(r["case_id"]) not in done]
    _log(f"propose: {len(rows)} cases selected, {len(done)} done, {len(todo)} to do (smoke={smoke})")
    if not todo:
        return {"n_cases": len(rows), "n_new": 0}

    kwargs: dict[str, Any] = {
        "model": model_repo,
        "revision": revision,
        "dtype": "bfloat16",
        "max_model_len": 12288,
        "max_num_seqs": 64,
        "gpu_memory_utilization": 0.88,
        "trust_remote_code": False,
        "seed": P8_SEED,
        "limit_mm_per_prompt": {"image": 0},
    }
    try:
        llm = LLM(**kwargs)
    except TypeError:
        kwargs.pop("limit_mm_per_prompt", None)
        llm = LLM(**kwargs)
    tok = llm.get_tokenizer()
    sp_main = SamplingParams(temperature=0.0, max_tokens=P8_MAX_NEW_TOKENS, seed=P8_SEED)
    sp_retry = SamplingParams(temperature=0.0, max_tokens=P8_RETRY_MAX_NEW_TOKENS, seed=P8_SEED)

    tot_out_tokens = 0
    tot_requests = 0
    t_start = time.perf_counter()
    for b0 in range(0, len(todo), batch_cases):
        batch = todo[b0 : b0 + batch_cases]
        reqs: list[dict[str, Any]] = []
        frags_by_case: dict[str, list[Any]] = {}
        for r in batch:
            cid = str(r["case_id"])
            frags = fragment_state(r["state"], lang=str(r["lang"]))
            frags_by_case[cid] = frags
            for ci, chunk in enumerate(chunk_fragments(frags)):
                msgs = build_messages(r["state"], r["questions"], str(r["primary_qid"]), chunk, variant=variant)
                reqs.append(
                    {
                        "case_id": cid,
                        "chunk": ci,
                        "frag_ids": [f.id for f in chunk],
                        "prompt": _render_prompt(tok, msgs),
                        "pass": "main",
                    }
                )
        t0 = time.perf_counter()
        outs = llm.generate([q["prompt"] for q in reqs], sp_main)
        proposals: dict[str, dict[str, dict[str, str]]] = {str(r["case_id"]): {} for r in batch}
        for q, o in zip(reqs, outs):
            text = o.outputs[0].text
            n_tok = len(o.outputs[0].token_ids)
            tot_out_tokens += n_tok
            parsed = parse_proposals(text, q["frag_ids"], fams)
            proposals[q["case_id"]].update(parsed)
            _append_jsonl(
                req_path,
                {
                    "case_id": q["case_id"],
                    "chunk": q["chunk"],
                    "pass": "main",
                    "frag_ids": q["frag_ids"],
                    "n_parsed": len(parsed),
                    "n_out_tokens": n_tok,
                    "output_text": text,
                },
            )
        tot_requests += len(reqs)

        # Retry pass: one fragment per request for fragments with fewer than 3 parsed values.
        by_id = {str(r["case_id"]): r for r in batch}
        retry_reqs: list[dict[str, Any]] = []
        for cid, frags in frags_by_case.items():
            for f in frags:
                got = proposals[cid].get(f.id, {})
                if len(got) < len(fams):
                    r = by_id[cid]
                    msgs = build_messages(r["state"], r["questions"], str(r["primary_qid"]), [f], variant=variant)
                    retry_reqs.append(
                        {"case_id": cid, "frag_ids": [f.id], "prompt": _render_prompt(tok, msgs)}
                    )
        if retry_reqs:
            routs = llm.generate([q["prompt"] for q in retry_reqs], sp_retry)
            for q, o in zip(retry_reqs, routs):
                text = o.outputs[0].text
                n_tok = len(o.outputs[0].token_ids)
                tot_out_tokens += n_tok
                parsed = parse_proposals(text, q["frag_ids"], fams)
                fid = q["frag_ids"][0]
                merged = dict(parsed.get(fid, {}))
                merged.update(proposals[q["case_id"]].get(fid, {}))  # main pass wins
                if merged:
                    proposals[q["case_id"]][fid] = merged
                _append_jsonl(
                    req_path,
                    {
                        "case_id": q["case_id"],
                        "chunk": -1,
                        "pass": "retry",
                        "frag_ids": q["frag_ids"],
                        "n_parsed": len(parsed),
                        "n_out_tokens": n_tok,
                        "output_text": text,
                    },
                )
            tot_requests += len(retry_reqs)

        for r in batch:
            cid = str(r["case_id"])
            frags = frags_by_case[cid]
            n_full = sum(1 for f in frags if len(proposals[cid].get(f.id, {})) == len(fams))
            _append_jsonl(
                out_path,
                {
                    "case_id": cid,
                    "split": r["split"],
                    "lang": r["lang"],
                    "prompt_version": prompt_version,
                    "proposer_repo": model_repo,
                    "proposer_revision": revision,
                    "fragments": [
                        {
                            "id": f.id,
                            "kind": f.kind,
                            "key": f.key,
                            "value_text": fragment_value_text(r["state"], f),
                        }
                        for f in frags
                    ],
                    "proposals": proposals[cid],
                    "n_fragments": len(frags),
                    "n_fragments_full": n_full,
                },
            )
        _log(
            f"propose batch {b0 // batch_cases + 1}: {len(batch)} cases, {len(reqs)} + {len(retry_reqs)} retry "
            f"requests in {time.perf_counter() - t0:.1f}s"
        )
    summary = {
        "n_cases": len(rows),
        "n_new": len(todo),
        "n_requests": tot_requests,
        "n_out_tokens": tot_out_tokens,
        "wall_s": time.perf_counter() - t_start,
        "proposer_repo": model_repo,
        "proposer_revision": revision,
        "prompt_version": prompt_version,
    }
    (run_dir / "propose_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    _log(f"propose done: {summary}")
    return summary


# ---------------------------------------------------------------------------
# Phase B: verify by value substitution on elephant-1 (Flide)
# ---------------------------------------------------------------------------


def effective_debias(questions: dict[str, Any]) -> int:
    """Same rule as `AttributionEngine._effective_debias` with `auto_debias_multichoice=True` (ADR-029)."""
    has_multichoice = any(
        q.get("type") == "choice" and isinstance(q.get("criteria"), dict) and len(q["criteria"]) >= 3
        for q in questions.values()
    )
    return 3 if has_multichoice else 1


def fragment_effect_counts(subs: list[dict[str, Any]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for s in subs:
        if s.get("valid") and s["shift"]["active"]:
            out[s["fid"]] = out.get(s["fid"], 0) + 1
    return out


def pick_pair_candidates(subs: list[dict[str, Any]], top_k: int = P8_PAIR_TOP_K) -> list[dict[str, Any]]:
    """For each fragment keep its valid value with the largest |delta_logit|; return the top-k fragments."""
    best: dict[str, dict[str, Any]] = {}
    for s in subs:
        if not s.get("valid"):
            continue
        cur = best.get(s["fid"])
        if cur is None or s["shift"]["delta_logit"] > cur["shift"]["delta_logit"]:
            best[s["fid"]] = s
    ranked = sorted(best.values(), key=lambda s: (-s["shift"]["delta_logit"], s["fid"]))
    return ranked[:top_k]


async def verify_case(
    client: Any,
    row: dict[str, Any],
    prop: dict[str, Any],
    *,
    families: tuple[str, ...] = VALUE_FAMILIES,
    pair_probe_enabled: bool = True,
) -> dict[str, Any]:
    from mneme_d1.experiments.benchmark.verify_test_health_blind import _sub_shift_metrics
    from mneme_d1.experiments.main_comparison.splits import compute_disputed_from_probs

    t0 = time.perf_counter()
    cid = str(row["case_id"])
    lang = str(row["lang"])
    state = row["state"]
    questions = row["questions"]
    pqid = str(row["primary_qid"])
    db = effective_debias(questions)
    frags = fragment_state(state, lang=lang)
    by_id = {f.id: f for f in frags}

    base_raw = await client.evaluate_one(state, questions, debias=db)
    base_ans = compute_disputed_from_probs(base_raw[pqid]["probs"])
    stored = {str(k): float(v) for k, v in row["stored_base_probs"].items()}
    parity = max(abs(float(base_ans["probs"].get(k, 0.0)) - v) for k, v in stored.items())

    subs: list[dict[str, Any]] = []
    items: list[tuple[Any, dict[str, Any]]] = []
    item_idx: list[int] = []
    for f in frags:
        vals = prop["proposals"].get(f.id, {})
        for fam in families:
            entry: dict[str, Any] = {"fid": f.id, "family": fam, "valid": False, "new_text": vals.get(fam)}
            if fam not in vals:
                entry["invalid_reason"] = "no_proposal"
            else:
                try:
                    new_state = substitute_fragments(state, [(f, vals[fam])], lang=lang)
                    client.check_token_limit(new_state, questions)
                except SubstitutionError as exc:
                    entry["invalid_reason"] = f"substitution: {exc}"
                except ValueError as exc:
                    entry["invalid_reason"] = f"token_limit: {exc}"
                else:
                    entry["valid"] = True
                    items.append((new_state, questions))
                    item_idx.append(len(subs))
            subs.append(entry)

    answers = await client.evaluate_batch(items, debias=db, max_batch_size=16) if items else []
    for idx, ans in zip(item_idx, answers):
        sub_ans = compute_disputed_from_probs(ans[pqid]["probs"])
        subs[idx]["probs"] = sub_ans["probs"]
        subs[idx]["argmax"] = sub_ans["argmax"]
        subs[idx]["shift"] = _sub_shift_metrics(base_ans, sub_ans)

    # Joint probe: only when no fragment holds its effect on at least two values (rule R2 is empty).
    eff = fragment_effect_counts(subs)
    pair_probe: dict[str, Any] = {"triggered": False, "pairs": []}
    if pair_probe_enabled and not any(n >= 2 for n in eff.values()):
        cands = pick_pair_candidates(subs)
        pair_items: list[tuple[Any, dict[str, Any]]] = []
        pair_meta: list[dict[str, Any]] = []
        for i in range(len(cands)):
            for j in range(i + 1, len(cands)):
                a, b = cands[i], cands[j]
                meta = {"fids": [a["fid"], b["fid"]], "families": [a["family"], b["family"]], "valid": False}
                try:
                    new_state = substitute_fragments(
                        state,
                        [(by_id[a["fid"]], a["new_text"]), (by_id[b["fid"]], b["new_text"])],
                        lang=lang,
                    )
                    client.check_token_limit(new_state, questions)
                except (SubstitutionError, ValueError) as exc:
                    meta["invalid_reason"] = str(exc)
                else:
                    meta["valid"] = True
                    pair_items.append((new_state, questions))
                pair_meta.append(meta)
        pair_answers = (
            await client.evaluate_batch(pair_items, debias=db, max_batch_size=16) if pair_items else []
        )
        it = iter(pair_answers)
        for meta in pair_meta:
            if meta["valid"]:
                sub_ans = compute_disputed_from_probs(next(it)[pqid]["probs"])
                meta["probs"] = sub_ans["probs"]
                meta["argmax"] = sub_ans["argmax"]
                meta["shift"] = _sub_shift_metrics(base_ans, sub_ans)
        pair_probe = {"triggered": True, "pairs": pair_meta}

    n_valid = sum(1 for s in subs if s["valid"])
    n_pair = sum(1 for m in pair_probe["pairs"] if m["valid"])
    return {
        "case_id": cid,
        "split": row["split"],
        "lang": lang,
        "effective_debias": db,
        "base_ans": {"probs": base_ans["probs"], "argmax": base_ans["argmax"], "disputed": base_ans["disputed"]},
        "base_parity_max_abs_diff": parity,
        "base_argmax_matches_stored": str(base_ans["argmax"]) == str(row["stored_chosen"]),
        "n_fragments": len(frags),
        "subs": subs,
        "pair_probe": pair_probe,
        "n_valid_subs": n_valid,
        "n_forward_passes": 1 + n_valid + n_pair,
        "wall_ms": (time.perf_counter() - t0) * 1000.0,
    }


async def run_verify_async(
    *,
    inputs_path: Path,
    run_dir: Path,
    base_url: str,
    smoke: bool,
    timeout_s: float,
    variant: str = "p8",
) -> dict[str, Any]:
    from mneme_d1.decision.flide_client import MAX_CONTEXT_TOKENS, FlideClient

    raw_dir = run_dir / "raw"
    out_path = raw_dir / "verify.jsonl"
    rows = select_cases(read_jsonl(inputs_path), smoke=smoke)
    props = {str(r["case_id"]): r for r in read_jsonl(raw_dir / "proposals.jsonl")}
    done = _done_ids(out_path)
    todo = [r for r in rows if str(r["case_id"]) not in done]
    missing = [str(r["case_id"]) for r in todo if str(r["case_id"]) not in props]
    if missing:
        raise RuntimeError(f"{len(missing)} cases have no proposals, e.g. {missing[:3]}")
    _log(f"verify: {len(rows)} cases selected, {len(done)} done, {len(todo)} to do (smoke={smoke})")

    t_start = time.perf_counter()
    n_pass = 0
    worst_parity = 0.0
    async with FlideClient(
        base_url=base_url, timeout_s=timeout_s, max_context_tokens=MAX_CONTEXT_TOKENS
    ) as client:
        for i, row in enumerate(todo):
            res = await verify_case(
                client,
                row,
                props[str(row["case_id"])],
                families=variant_families(variant),
                pair_probe_enabled=(variant != "p8b"),
            )
            _append_jsonl(out_path, res)
            n_pass += int(res["n_forward_passes"])
            worst_parity = max(worst_parity, float(res["base_parity_max_abs_diff"]))
            if (i + 1) % 25 == 0 or (i + 1) == len(todo):
                _log(
                    f"verify {i + 1}/{len(todo)} cases, {n_pass} passes, "
                    f"{time.perf_counter() - t_start:.0f}s, worst base parity {worst_parity:.2e}"
                )
    summary = {
        "n_cases": len(rows),
        "n_new": len(todo),
        "n_forward_passes_new": n_pass,
        "wall_s": time.perf_counter() - t_start,
        "worst_base_parity_new": worst_parity,
        "base_parity_tol": P8_BASE_PARITY_TOL,
    }
    (run_dir / "verify_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    _log(f"verify done: {summary}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Pilot P8 GPU runners")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("propose")
    p1.add_argument("--inputs", required=True)
    p1.add_argument("--run-dir", required=True)
    p1.add_argument("--smoke", action="store_true")
    p1.add_argument("--model-repo", default=None)
    p1.add_argument("--revision", default=None)
    p1.add_argument("--variant", choices=("p8", "p8b"), default="p8")
    p2 = sub.add_parser("verify")
    p2.add_argument("--inputs", required=True)
    p2.add_argument("--run-dir", required=True)
    p2.add_argument("--base-url", required=True)
    p2.add_argument("--smoke", action="store_true")
    p2.add_argument("--timeout-s", type=float, default=180.0)
    p2.add_argument("--variant", choices=("p8", "p8b"), default="p8")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    _log(f"inputs sha256 = {sha256_file(args.inputs)}")
    if args.cmd == "propose":
        run_propose(
            inputs_path=Path(args.inputs),
            run_dir=run_dir,
            smoke=bool(args.smoke),
            model_repo=str(args.model_repo or (P8B_PROPOSER_REPO if args.variant == "p8b" else P8_PROPOSER_REPO)),
            revision=str(args.revision or (P8B_PROPOSER_REV if args.variant == "p8b" else P8_PROPOSER_REV)),
            variant=str(args.variant),
        )
    else:
        asyncio.run(
            run_verify_async(
                inputs_path=Path(args.inputs),
                run_dir=run_dir,
                base_url=str(args.base_url),
                smoke=bool(args.smoke),
                timeout_s=float(args.timeout_s),
                variant=str(args.variant),
            )
        )


if __name__ == "__main__":
    main()
