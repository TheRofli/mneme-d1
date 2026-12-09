"""Stage E1 HTTP `/v1/systemone` execution client (works with Flide, vLLM, and mock servers).

Executes sections E1.2 through E1.6 deterministically against a running `/v1/systemone`
endpoint and flushes every record line-by-line into `runs/<run>/raw/*.jsonl`.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import random
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx

from mneme_d1.experiments.serving.schema import normalize_answer, read_jsonl

BATCH_PERM_SEEDS = (101, 202, 303)


def query_nvidia_vram_gib() -> float | None:
    """Return total GPU memory currently used on GPU 0 in GiB via nvidia-smi."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        first = out.strip().splitlines()[0].strip()
        return float(first) / 1024.0
    except Exception:
        return None


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def _extract_server_ms(resp_json: dict[str, Any], headers: httpx.Headers) -> float | None:
    for key in ("latency_ms", "forward_ms", "elapsed_ms"):
        if key in resp_json and resp_json[key] is not None:
            return float(resp_json[key])
    for hdr in ("x-forward-time-ms", "x-latency-ms", "x-process-time-ms"):
        if hdr in headers:
            try:
                return float(headers[hdr])
            except ValueError:
                pass
    return None


def _build_payload(
    state: Any,
    questions: dict[str, Any],
    model_name: str | None = None,
    include_chat_kwargs: bool = False,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"state": state, "questions": questions}
    if model_name:
        payload["model"] = model_name
    if include_chat_kwargs:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    return payload


async def _post_one(
    client: httpx.AsyncClient,
    url: str,
    state: Any,
    questions: dict[str, Any],
    model_name: str | None = None,
    include_chat_kwargs: bool = False,
    query_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = _build_payload(state, questions, model_name=model_name, include_chat_kwargs=include_chat_kwargs)
    t0 = time.perf_counter()
    try:
        resp = await client.post(url, json=payload, params=query_params)
        wall_ms = (time.perf_counter() - t0) * 1000.0
    except Exception as exc:
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "http_status": None,
            "client_wall_ms": wall_ms,
            "server_forward_ms": None,
            "answers": None,
            "error": f"{type(exc).__name__}: {exc}",
        }

    if resp.status_code != 200:
        return {
            "http_status": resp.status_code,
            "client_wall_ms": wall_ms,
            "server_forward_ms": None,
            "answers": None,
            "error": resp.text[:500],
        }

    data = resp.json()
    raw_answers = data.get("answers", {})
    diags = data.get("diagnostics", {}) if isinstance(data.get("diagnostics"), dict) else {}
    norm_answers = {
        qid: normalize_answer(qspec, raw_answers[qid], diagnostics=diags.get(qid))
        for qid, qspec in questions.items()
    }
    return {
        "http_status": 200,
        "client_wall_ms": wall_ms,
        "server_forward_ms": _extract_server_ms(data, resp.headers),
        "answers": norm_answers,
        "usage": data.get("usage"),
        "error": None,
    }


async def _post_multi_body(
    client: httpx.AsyncClient,
    url: str,
    items: list[tuple[Any, dict[str, Any]]],
    model_name: str | None = None,
    include_chat_kwargs: bool = False,
) -> tuple[float, list[dict[str, Any]]]:
    """Send Flide multi-request array body `POST /v1/systemone`."""
    payloads = [
        _build_payload(st, qs, model_name=model_name, include_chat_kwargs=include_chat_kwargs)
        for st, qs in items
    ]
    t0 = time.perf_counter()
    resp = await client.post(url, json={"requests": payloads})
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if resp.status_code != 200:
        raise RuntimeError(f"Multi-request POST failed with {resp.status_code}: {resp.text[:400]}")
    body = resp.json()
    resp_list = body if isinstance(body, list) else body.get("results", body.get("responses"))
    if not isinstance(resp_list, list) or len(resp_list) != len(items):
        raise RuntimeError(f"Unexpected multi-request response shape: {type(body)}")
    out: list[dict[str, Any]] = []
    for (st, qs), data in zip(items, resp_list):
        raw_answers = data.get("answers", {})
        diags = data.get("diagnostics", {}) if isinstance(data.get("diagnostics"), dict) else {}
        norm_answers = {
            qid: normalize_answer(qspec, raw_answers[qid], diagnostics=diags.get(qid))
            for qid, qspec in qs.items()
        }
        out.append({"http_status": 200, "answers": norm_answers, "usage": data.get("usage"), "error": None})
    return wall_ms, out


async def _run_case_single_q(
    client: httpx.AsyncClient,
    url: str,
    case: dict[str, Any],
    model_name: str | None,
    include_chat_kwargs: bool,
    query_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Ask every question of a case as an individual `1 q / req` call."""
    answers: dict[str, Any] = {}
    q_latencies: dict[str, float] = {}
    errors: dict[str, str] = {}
    total_ms = 0.0
    for qid, qspec in case["questions"].items():
        res = await _post_one(
            client, url, case["state"], {qid: qspec},
            model_name=model_name, include_chat_kwargs=include_chat_kwargs, query_params=query_params,
        )
        total_ms += res["client_wall_ms"]
        q_latencies[qid] = res["client_wall_ms"]
        if res["http_status"] == 200 and res["answers"]:
            answers[qid] = res["answers"][qid]
        else:
            errors[qid] = f"status={res['http_status']} err={res['error']}"
    return {
        "case_id": case["case_id"],
        "section": case["section"],
        "http_status": 200 if not errors else 500,
        "client_wall_ms": total_ms,
        "per_question_ms": q_latencies,
        "answers": answers,
        "errors": errors or None,
    }


def _select_eval_83(suite_rows: list[dict[str, Any]], smoke_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    s1 = [r for r in suite_rows if r["section"] == "S1"]
    s5_oracle = [r for r in suite_rows if r["section"] == "S5" and r.get("in_oracle_eval")]
    out = s1 + smoke_rows + s5_oracle
    assert len(out) == 83, f"Expected 83 eval cases, got {len(out)}"
    return out


async def run_suite_against_endpoint(
    base_url: str,
    suite_path: Path,
    smoke_path: Path,
    raw_dir: Path,
    engine_kind: str,
    model_name: str | None = None,
    multi_request_body: bool = False,
    run_debias3: bool = False,
    only_tasks: set[str] | None = None,
    n_lat_short: int = 30,
    n_lat_long: int = 15,
    n_lat_batch: int = 10,
    n_warmup: int = 5,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Execute Stage E1 tasks against `base_url/v1/systemone` and write `raw/*.jsonl`."""
    url = base_url.rstrip("/") + "/v1/systemone"
    include_chat_kwargs = engine_kind == "vllm"
    suite_rows = read_jsonl(suite_path)
    smoke_rows = read_jsonl(smoke_path)
    raw_dir.mkdir(parents=True, exist_ok=True)

    idle_vram = query_nvidia_vram_gib()
    peak_vram = idle_vram

    def _update_vram() -> float | None:
        nonlocal peak_vram
        cur = query_nvidia_vram_gib()
        if cur is not None and (peak_vram is None or cur > peak_vram):
            peak_vram = cur
        return cur

    def _wanted(task: str) -> bool:
        return only_tasks is None or task in only_tasks

    summary: dict[str, Any] = {"engine_kind": engine_kind, "url": url, "idle_vram_gib": idle_vram}

    limits = httpx.Limits(max_connections=32, max_keepalive_connections=32)
    async with httpx.AsyncClient(timeout=timeout_s, limits=limits) as client:
        # 1. E1.2: 83 cases strictly `1 q / req`
        eval_83_cases = _select_eval_83(suite_rows, smoke_rows)
        eval_83_baseline: dict[str, dict[str, Any]] = {}
        if _wanted("eval_83"):
            out_p = raw_dir / "eval_83.jsonl"
            if out_p.exists():
                out_p.unlink()
            for c in eval_83_cases:
                rec = await _run_case_single_q(client, url, c, model_name, include_chat_kwargs)
                _append_jsonl(out_p, rec)
                eval_83_baseline[c["case_id"]] = rec
            _update_vram()
            summary["eval_83_count"] = len(eval_83_cases)

        # 2. E1.3.1: Repeat noise — 20 fixed cases (10 EN + 10 RU from S1), 10 interleaved rounds
        s1_en_10 = [r for r in suite_rows if r["section"] == "S1" and r["lang"] == "en"][:10]
        s1_ru_10 = [r for r in suite_rows if r["section"] == "S1" and r["lang"] == "ru"][:10]
        noise_20 = s1_en_10 + s1_ru_10

        if _wanted("noise_repeat"):
            out_p = raw_dir / "noise_repeat.jsonl"
            if out_p.exists():
                out_p.unlink()
            for rnd in range(1, 11):
                for c in noise_20:
                    first_qid = next(iter(c["questions"]))
                    res = await _post_one(
                        client, url, c["state"], {first_qid: c["questions"][first_qid]},
                        model_name=model_name, include_chat_kwargs=include_chat_kwargs,
                    )
                    _append_jsonl(out_p, {
                        "round": rnd, "case_id": c["case_id"],
                        "client_wall_ms": res["client_wall_ms"],
                        "answers": res["answers"], "error": res["error"],
                    })
            _update_vram()

        # 3. E1.3.2: Batch invariance — 24 heterogeneous cases (20 + 4 S5 lengths 512..4096), batch=1/4/8, 3 seeds
        s5_hetero = [
            r for r in suite_rows
            if r["section"] == "S5" and not r.get("is_derived") and r["target_state_tokens"] in (512, 1024, 2000, 4096)
        ]
        batch_24 = noise_20 + s5_hetero
        assert len(batch_24) == 24

        if _wanted("noise_batch"):
            out_p = raw_dir / "noise_batch.jsonl"
            if out_p.exists():
                out_p.unlink()
            # batch=1 baseline
            for c in batch_24:
                first_qid = next(iter(c["questions"]))
                res = await _post_one(
                    client, url, c["state"], {first_qid: c["questions"][first_qid]},
                    model_name=model_name, include_chat_kwargs=include_chat_kwargs,
                )
                _append_jsonl(out_p, {
                    "batch_size": 1, "perm_seed": 0, "case_id": c["case_id"],
                    "client_wall_ms": res["client_wall_ms"], "answers": res["answers"], "error": res["error"],
                })
            # batch=4 and batch=8 across 3 fixed seeds
            for bs in (4, 8):
                for pseed in BATCH_PERM_SEEDS:
                    perm = list(batch_24)
                    random.Random(pseed + bs).shuffle(perm)
                    for start in range(0, len(perm), bs):
                        chunk = perm[start : start + bs]
                        items = [(c["state"], {next(iter(c["questions"])): c["questions"][next(iter(c["questions"]))]}) for c in chunk]
                        if multi_request_body:
                            w_ms, results = await _post_multi_body(client, url, items, model_name, include_chat_kwargs)
                        else:
                            t0 = time.perf_counter()
                            results = await asyncio.gather(*[
                                _post_one(client, url, st, qs, model_name=model_name, include_chat_kwargs=include_chat_kwargs)
                                for st, qs in items
                            ])
                            w_ms = (time.perf_counter() - t0) * 1000.0
                        for c, res in zip(chunk, results):
                            _append_jsonl(out_p, {
                                "batch_size": bs, "actual_chunk_size": len(chunk),
                                "perm_seed": pseed, "case_id": c["case_id"],
                                "batch_wall_ms": w_ms, "answers": res["answers"], "error": res["error"],
                            })
            _update_vram()

        # 4. E1.3.3: Cosmetic noise — 90 S2 variations (60 EN + 30 RU)
        s2_cases = [r for r in suite_rows if r["section"] == "S2"]
        if _wanted("noise_cosmetic"):
            out_p = raw_dir / "noise_cosmetic.jsonl"
            if out_p.exists():
                out_p.unlink()
            for c in s2_cases:
                rec = await _run_case_single_q(client, url, c, model_name, include_chat_kwargs)
                rec.update({
                    "parent_case_id": c["parent_case_id"],
                    "lang": c["lang"],
                    "cosmetic_subtype": c["cosmetic_subtype"],
                    "variant_idx": c["variant_idx"],
                })
                _append_jsonl(out_p, rec)
            _update_vram()

        # 5. E1.4: Latency across lengths + 8/16 ablation batches + VRAM
        s5_bases = [r for r in suite_rows if r["section"] == "S5" and not r.get("is_derived")]
        if _wanted("latency"):
            out_p = raw_dir / "latency.jsonl"
            if out_p.exists():
                out_p.unlink()
            for c in s5_bases:
                tgt = int(c["target_state_tokens"])
                n_runs = n_lat_short if tgt <= 2000 else n_lat_long
                for n_q, q_key in ((1, "questions_1q"), (5, "questions_5q")):
                    qs = c[q_key]
                    for step in range(n_warmup + n_runs):
                        is_warm = step < n_warmup
                        res = await _post_one(
                            client, url, c["state"], qs,
                            model_name=model_name, include_chat_kwargs=include_chat_kwargs,
                        )
                        cur_vram = _update_vram() if step == n_warmup + n_runs - 1 else None
                        _append_jsonl(out_p, {
                            "mode": "single", "warmup": is_warm, "run_idx": step,
                            "case_id": c["case_id"], "target_state_tokens": tgt,
                            "actual_state_tokens": c["actual_state_tokens"],
                            "n_questions": n_q,
                            "client_wall_ms": res["client_wall_ms"],
                            "server_forward_ms": res["server_forward_ms"],
                            "usage": res.get("usage"),
                            "idle_vram_gib": idle_vram,
                            "peak_vram_gib": peak_vram if cur_vram is not None else None,
                            "error": res["error"],
                        })
            # 8 and 16 ablation batches for lengths 512 and 2000
            for tgt in (512, 2000):
                abls = [
                    r for r in suite_rows
                    if r["section"] == "S5" and r.get("is_derived") and r["target_state_tokens"] == tgt
                ]
                assert len(abls) == 16
                for bs in (8, 16):
                    subset = abls[:bs]
                    items = [(a["state"], a["questions"]) for a in subset]
                    for step in range(3 + n_lat_batch):
                        is_warm = step < 3
                        if multi_request_body:
                            w_ms, _ = await _post_multi_body(client, url, items, model_name, include_chat_kwargs)
                        else:
                            t0 = time.perf_counter()
                            await asyncio.gather(*[
                                _post_one(client, url, st, qs, model_name=model_name, include_chat_kwargs=include_chat_kwargs)
                                for st, qs in items
                            ])
                            w_ms = (time.perf_counter() - t0) * 1000.0
                        cur_vram = _update_vram() if step == 3 + n_lat_batch - 1 else None
                        _append_jsonl(out_p, {
                            "mode": "ablation_batch", "warmup": is_warm, "run_idx": step,
                            "target_state_tokens": tgt, "batch_size": bs,
                            "client_wall_ms": w_ms,
                            "idle_vram_gib": idle_vram,
                            "peak_vram_gib": peak_vram if cur_vram is not None else None,
                        })

        # 6. E1.4: Overflow 17,000 tokens + post-overflow liveness probe
        s6_case = next(r for r in suite_rows if r["section"] == "S6")
        if _wanted("overflow"):
            out_p = raw_dir / "overflow.jsonl"
            if out_p.exists():
                out_p.unlink()
            res_ov = await _post_one(
                client, url, s6_case["state"], s6_case["questions"],
                model_name=model_name, include_chat_kwargs=include_chat_kwargs,
            )
            _append_jsonl(out_p, {
                "probe": "overflow_17000",
                "case_id": s6_case["case_id"],
                "actual_state_tokens": s6_case["actual_state_tokens"],
                "http_status": res_ov["http_status"],
                "refused": res_ov["http_status"] != 200,
                "client_wall_ms": res_ov["client_wall_ms"],
                "error": res_ov["error"],
            })
            # Liveness probe using first S1 case
            probe_c = s1_en_10[0]
            first_qid = next(iter(probe_c["questions"]))
            res_live = await _post_one(
                client, url, probe_c["state"], {first_qid: probe_c["questions"][first_qid]},
                model_name=model_name, include_chat_kwargs=include_chat_kwargs,
            )
            max_diff = None
            if res_live["http_status"] == 200 and probe_c["case_id"] in eval_83_baseline:
                base_ans = eval_83_baseline[probe_c["case_id"]]["answers"].get(first_qid)
                if base_ans and res_live["answers"]:
                    max_diff = max(
                        abs(float(res_live["answers"][first_qid]["probs"][o]) - float(base_ans["probs"][o]))
                        for o in base_ans["probs"]
                    )
            _append_jsonl(out_p, {
                "probe": "post_overflow_liveness",
                "case_id": probe_c["case_id"],
                "http_status": res_live["http_status"],
                "client_wall_ms": res_live["client_wall_ms"],
                "max_diff_vs_baseline": max_diff,
                "error": res_live["error"],
            })

        # 7. E1.4 / S3: Empty-state probes (S7)
        s7_cases = [r for r in suite_rows if r["section"] == "S7"]
        if _wanted("empty_state"):
            out_p = raw_dir / "empty_state.jsonl"
            if out_p.exists():
                out_p.unlink()
            for c in s7_cases:
                res = await _post_one(
                    client, url, c["state"], c["questions"],
                    model_name=model_name, include_chat_kwargs=include_chat_kwargs,
                )
                _append_jsonl(out_p, {
                    "case_id": c["case_id"],
                    "state_repr": repr(c["state"]),
                    "http_status": res["http_status"],
                    "client_wall_ms": res["client_wall_ms"],
                    "answers": res["answers"],
                    "error": res["error"],
                })

        # 8. E1.5 (S1): Multi-question interference (30 cases x 5 questions)
        s1_5q = [r for r in suite_rows if r["section"] == "S1" and r.get("n_questions") == 5]
        assert len(s1_5q) == 30
        if _wanted("multiq"):
            out_p = raw_dir / "multiq.jsonl"
            if out_p.exists():
                out_p.unlink()
            for c in s1_5q:
                for qid, qspec in c["questions"].items():
                    res = await _post_one(
                        client, url, c["state"], {qid: qspec},
                        model_name=model_name, include_chat_kwargs=include_chat_kwargs,
                    )
                    _append_jsonl(out_p, {
                        "mode": "single_q", "case_id": c["case_id"], "question_id": qid,
                        "client_wall_ms": res["client_wall_ms"], "answers": res["answers"], "error": res["error"],
                    })
                res5 = await _post_one(
                    client, url, c["state"], c["questions"],
                    model_name=model_name, include_chat_kwargs=include_chat_kwargs,
                )
                _append_jsonl(out_p, {
                    "mode": "bundled_5q", "case_id": c["case_id"],
                    "client_wall_ms": res5["client_wall_ms"], "answers": res5["answers"], "error": res5["error"],
                })

        # 9. E1.6 (B4): Option-order sensitivity (+ optional Flide ?debias=3)
        s4_cases = [r for r in suite_rows if r["section"] == "S4"]
        if _wanted("option_order"):
            out_p = raw_dir / "option_order.jsonl"
            if out_p.exists():
                out_p.unlink()
            debias_modes = [1, 3] if run_debias3 else [1]
            for db in debias_modes:
                params = {"debias": db} if db > 1 else None
                for c in s4_cases:
                    res = await _post_one(
                        client, url, c["state"], c["questions"],
                        model_name=model_name, include_chat_kwargs=include_chat_kwargs, query_params=params,
                    )
                    _append_jsonl(out_p, {
                        "case_id": c["case_id"], "order_pair_id": c["order_pair_id"],
                        "order": c["order"], "lang": c["lang"], "n_options": c["n_options"],
                        "debias": db, "client_wall_ms": res["client_wall_ms"],
                        "answers": res["answers"], "error": res["error"],
                    })

        # 10. E1.6 (A3): Abstention on S3 + false-abstention control on 10 answerable S1 cases
        s3_cases = [r for r in suite_rows if r["section"] == "S3"]
        if _wanted("abstention"):
            out_p = raw_dir / "abstention.jsonl"
            if out_p.exists():
                out_p.unlink()
            for c in s3_cases:
                res = await _post_one(
                    client, url, c["state"], c["questions"],
                    model_name=model_name, include_chat_kwargs=include_chat_kwargs,
                )
                _append_jsonl(out_p, {
                    "subset": "s3_unanswerable", "case_id": c["case_id"], "lang": c["lang"],
                    "client_wall_ms": res["client_wall_ms"], "answers": res["answers"], "error": res["error"],
                })
            # False-abstention control: first choice question of 5 EN + 5 RU clear S1 cases with an explicit `idk` option
            ctrl_cases = s1_en_10[:5] + s1_ru_10[:5]
            for c in ctrl_cases:
                choice_qid, choice_q = next((k, v) for k, v in c["questions"].items() if v["type"] == "choice")
                q_copy = copy.deepcopy(choice_q)
                q_copy["criteria"]["idk"] = (
                    "I don't know — insufficient information" if c["lang"] == "en"
                    else "Не знаю — недостаточно данных"
                )
                res = await _post_one(
                    client, url, c["state"], {choice_qid: q_copy},
                    model_name=model_name, include_chat_kwargs=include_chat_kwargs,
                )
                _append_jsonl(out_p, {
                    "subset": "control_answerable", "case_id": c["case_id"], "lang": c["lang"],
                    "client_wall_ms": res["client_wall_ms"], "answers": res["answers"], "error": res["error"],
                })

    summary["peak_vram_gib"] = peak_vram
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage E1 client against a /v1/systemone endpoint.")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--smoke20", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--engine-kind", choices=["flide", "vllm", "oracle", "mock"], required=True)
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--multi-request-body", action="store_true")
    parser.add_argument("--run-debias3", action="store_true")
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--n-lat-short", type=int, default=30)
    parser.add_argument("--n-lat-long", type=int, default=15)
    parser.add_argument("--n-lat-batch", type=int, default=10)
    parser.add_argument("--n-warmup", type=int, default=5)
    args = parser.parse_args()

    res = asyncio.run(
        run_suite_against_endpoint(
            base_url=args.base_url,
            suite_path=args.suite,
            smoke_path=args.smoke20,
            raw_dir=args.raw_dir,
            engine_kind=args.engine_kind,
            model_name=args.model_name,
            multi_request_body=args.multi_request_body,
            run_debias3=args.run_debias3,
            only_tasks=set(args.tasks) if args.tasks else None,
            n_lat_short=args.n_lat_short,
            n_lat_long=args.n_lat_long,
            n_lat_batch=args.n_lat_batch,
            n_warmup=args.n_warmup,
        )
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
