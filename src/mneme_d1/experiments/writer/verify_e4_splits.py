"""Deterministic anti-leakage verifier (`E4-G0`) and `E4-Eval` freezer for Stage Э4-B.

SECURITY & QUARANTINE CONTRACT (`protocols/E4-writer-lora-2026-12-05.md` §3.1):
- NEVER opens, reads, or touches `data/frozen/e3_v0/test.jsonl`, `tabular_test.jsonl`,
  or `test_gt_elephant1.jsonl`.
- Quarantined `E3-Test` domains are checked strictly against the hardcoded set
  `E3_TEST_QUARANTINE_DOMAINS`.
- Refuses to overwrite an already-frozen `E4-Eval` directory (`AGENTS.md` Rule 8).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from mneme_d1.measure.fragments import fragment_state
from mneme_d1.writer.format_v2 import SUPPORTED_LANGS

# Hardcoded E3-Test quarantine domain list — test files are NEVER opened!
E3_TEST_QUARANTINE_DOMAINS: frozenset[str] = frozenset(
    {
        "insurance_claim",
        "clinical_triage",
        "procurement_approval",
    }
)

# 10 strictly isolated E4-Train / E4-Val domains (0% overlap with E4-Eval and E3-Test)
E4_TRAIN_DOMAINS: tuple[str, ...] = (
    "vendor_onboarding",
    "service_refund",
    "it_access_request",
    "expense_reimbursement",
    "bug_triage",
    "shipping_delay",
    "hr_leave_approval",
    "warehouse_allocation",
    "support_tier_routing",
    "contract_renewal",
)

# 5 strictly held-out E4-Eval domains (3 from E3-Dev + 2 brand-new)
E4_EVAL_DEV_DOMAINS: tuple[str, ...] = (
    "loan_underwriting",
    "content_moderation",
    "incident_response",
)
E4_EVAL_NEW_DOMAINS: tuple[str, ...] = (
    "patent_screening",
    "fleet_maintenance",
)
E4_EVAL_DOMAINS: tuple[str, ...] = E4_EVAL_DEV_DOMAINS + E4_EVAL_NEW_DOMAINS

_REAL_SOURCE_KINDS: frozenset[str] = frozenset(
    {"real", "real_reused", "real_fresh", "real_input"}
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def normalize_span(span: str) -> str:
    """Canonical lowercase whitespace-normalized span for exact anti-leakage matching."""
    return " ".join(span.strip().lower().split())


def is_real_source(row: dict[str, Any]) -> bool:
    sk = str(row.get("source_kind") or "").strip().lower()
    if sk in _REAL_SOURCE_KINDS:
        return True
    if sk.startswith("real"):
        return True
    return False


def extract_row_ids(row: dict[str, Any]) -> set[str]:
    ids: set[str] = set()
    for key in ("card_id", "case_id"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            ids.add(val.strip())
    mc = row.get("measured_card")
    if isinstance(mc, dict) and isinstance(mc.get("decision_id"), str) and mc["decision_id"].strip():
        ids.add(mc["decision_id"].strip())
    return ids


def extract_normalized_spans(row: dict[str, Any]) -> set[str]:
    """Extract all normalized factor spans from a card record OR fragments from a raw input."""
    spans: set[str] = set()

    wcard = row.get("writer_card")
    if isinstance(wcard, dict):
        for sec in ("for", "against"):
            for item in wcard.get(sec) or []:
                if isinstance(item, dict) and isinstance(item.get("fact"), str):
                    norm = normalize_span(item["fact"])
                    if norm:
                        spans.add(norm)
        md = wcard.get("main_difference")
        if isinstance(md, dict) and isinstance(md.get("fact"), str):
            norm = normalize_span(md["fact"])
            if norm:
                spans.add(norm)

    mcard = row.get("measured_card") or row.get("card")
    if isinstance(mcard, dict):
        for sec in ("for_factors", "against_factors"):
            for item in mcard.get(sec) or []:
                if isinstance(item, dict) and isinstance(item.get("span"), str):
                    norm = normalize_span(item["span"])
                    if norm:
                        spans.add(norm)
        md = mcard.get("main_difference")
        if isinstance(md, dict) and isinstance(md.get("span"), str):
            norm = normalize_span(md["span"])
            if norm:
                spans.add(norm)

    # Raw System One input (pre-measurement staging verification): extract ALL fragments!
    if not isinstance(wcard, dict) and not isinstance(mcard, dict) and "state" in row:
        lang = str(row.get("lang") or "en")
        frags = fragment_state(row["state"], lang=lang)
        for frag in frags:
            norm = normalize_span(frag.raw_text)
            if norm:
                spans.add(norm)

    return spans


def _summarize_split(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    n_real = sum(1 for r in rows if is_real_source(r))
    by_lang = Counter(str(r.get("lang") or "") for r in rows)
    by_dom = Counter(str(r.get("domain") or "") for r in rows)
    by_src = Counter(str(r.get("source_kind") or "unknown") for r in rows)
    by_fmt = Counter(str(r.get("format") or "unknown") for r in rows)
    dev_dom_n = sum(c for d, c in by_dom.items() if d in E4_EVAL_DEV_DOMAINS)
    new_dom_n = sum(c for d, c in by_dom.items() if d in E4_EVAL_NEW_DOMAINS)

    rev_n = sum(1 for r in rows if bool(r.get("has_reversed_sign")))
    empty_n = 0
    unstable_n = 0
    no_md_n = 0
    empty_sec_n = 0
    cov_counts: Counter[str] = Counter()
    card_n = 0
    for r in rows:
        mc = r.get("measured_card") or r.get("card")
        if isinstance(mc, dict):
            card_n += 1
            if bool(mc.get("empty_state_flag")):
                empty_n += 1
            fs = mc.get("format_stability")
            if isinstance(fs, dict) and bool(fs.get("format_unstable")):
                unstable_n += 1
            if mc.get("main_difference") is None:
                no_md_n += 1
            if not (mc.get("for_factors") or []) or not (mc.get("against_factors") or []):
                empty_sec_n += 1
            suff = mc.get("sufficiency") or mc.get("completeness") or {}
            cov_counts[str(suff.get("coverage_status") or "unknown")] += 1

    return {
        "total": n,
        "real_count": n_real,
        "real_share": round(n_real / n, 4) if n else 0.0,
        "by_lang": dict(sorted(by_lang.items())),
        "by_domain": dict(sorted(by_dom.items())),
        "eval_dev_domains_count": dev_dom_n,
        "eval_new_domains_count": new_dom_n,
        "by_source_kind": dict(sorted(by_src.items())),
        "by_format": dict(sorted(by_fmt.items())),
        "card_rows": card_n,
        "reversed_sign_count": rev_n,
        "reversed_sign_share": round(rev_n / card_n, 4) if card_n else 0.0,
        "empty_section_count": empty_sec_n,
        "empty_section_share": round(empty_sec_n / card_n, 4) if card_n else 0.0,
        "empty_state_count": empty_n,
        "empty_state_share": round(empty_n / card_n, 4) if card_n else 0.0,
        "no_main_diff_count": no_md_n,
        "no_main_diff_share": round(no_md_n / card_n, 4) if card_n else 0.0,
        "format_unstable_count": unstable_n,
        "format_unstable_share": round(unstable_n / card_n, 4) if card_n else 0.0,
        "coverage_status_counts": dict(sorted(cov_counts.items())),
    }


def verify_e4_splits(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    *,
    min_real_share: float = 0.30,
    expected_eval_per_lang: int = 1000,
    check_real_share: bool = True,
    check_eval_counts: bool = True,
) -> dict[str, Any]:
    """Run all `E4-G0` anti-leakage and composition checks across Train, Val, and Eval."""
    errors: list[str] = []
    leaks: dict[str, Any] = {}

    split_map = {"train": train_rows, "val": val_rows, "eval": eval_rows}

    # 1. Quarantine check (hardcoded domain list only — NEVER opens test.jsonl!)
    quarantine_hits: list[dict[str, str]] = []
    for sname, rows in split_map.items():
        for r in rows:
            dom = str(r.get("domain") or "")
            if dom in E3_TEST_QUARANTINE_DOMAINS:
                quarantine_hits.append(
                    {"split": sname, "domain": dom, "id": str(r.get("card_id") or r.get("case_id") or "")}
                )
    if quarantine_hits:
        errors.append(f"Quarantine E3-Test domain leak detected ({len(quarantine_hits)} rows)")
        leaks["quarantine_hits"] = quarantine_hits[:10]

    # 2. Strict domain isolation between Train/Val and Eval
    train_doms = {str(r.get("domain") or "") for r in train_rows}
    val_doms = {str(r.get("domain") or "") for r in val_rows}
    eval_doms = {str(r.get("domain") or "") for r in eval_rows}

    tv_eval_dom_overlap = sorted((train_doms | val_doms) & eval_doms)
    bad_train_doms = sorted(train_doms - set(E4_TRAIN_DOMAINS))
    bad_val_doms = sorted(val_doms - set(E4_TRAIN_DOMAINS))
    bad_eval_doms = sorted(eval_doms - set(E4_EVAL_DOMAINS))

    if tv_eval_dom_overlap:
        errors.append(f"Domain overlap between Train/Val and Eval: {tv_eval_dom_overlap}")
        leaks["domain_overlap"] = tv_eval_dom_overlap
    if bad_train_doms:
        errors.append(f"Unexpected Train domains outside E4_TRAIN_DOMAINS: {bad_train_doms}")
    if bad_val_doms:
        errors.append(f"Unexpected Val domains outside E4_TRAIN_DOMAINS: {bad_val_doms}")
    if bad_eval_doms:
        errors.append(f"Unexpected Eval domains outside E4_EVAL_DOMAINS: {bad_eval_doms}")

    # 3. ID uniqueness within and across splits
    split_ids: dict[str, set[str]] = {}
    within_dups: dict[str, list[str]] = {}
    for sname, rows in split_map.items():
        seen_primary: set[str] = set()
        dups: list[str] = []
        all_ids: set[str] = set()
        for r in rows:
            pid = str(r.get("card_id") or r.get("case_id") or "").strip()
            if not pid:
                errors.append(f"Missing card_id/case_id in split {sname}")
                continue
            if pid in seen_primary:
                dups.append(pid)
            seen_primary.add(pid)
            all_ids.update(extract_row_ids(r))
        split_ids[sname] = all_ids
        if dups:
            within_dups[sname] = dups[:10]
            errors.append(f"Duplicate primary IDs inside {sname}: {len(dups)}")

    id_overlaps: dict[str, list[str]] = {}
    for a, b in (("train", "val"), ("train", "eval"), ("val", "eval")):
        ov = sorted(split_ids[a] & split_ids[b])
        if ov:
            id_overlaps[f"{a}_vs_{b}"] = ov[:10]
            errors.append(f"ID overlap {a} vs {b}: {len(ov)} shared IDs")
    if within_dups:
        leaks["within_duplicate_ids"] = within_dups
    if id_overlaps:
        leaks["cross_split_id_overlaps"] = id_overlaps

    # 4. Exact normalized span disjointness across Train, Val, and Eval
    split_spans: dict[str, set[str]] = {}
    for sname, rows in split_map.items():
        sp_set: set[str] = set()
        for r in rows:
            sp_set.update(extract_normalized_spans(r))
        split_spans[sname] = sp_set

    span_overlaps: dict[str, int] = {}
    span_samples: dict[str, list[str]] = {}
    for a, b in (("train", "val"), ("train", "eval"), ("val", "eval")):
        ov = sorted(split_spans[a] & split_spans[b])
        span_overlaps[f"{a}_vs_{b}"] = len(ov)
        if ov:
            span_samples[f"{a}_vs_{b}"] = ov[:10]
            errors.append(f"Exact normalized span overlap {a} vs {b}: {len(ov)} spans")
    if span_samples:
        leaks["span_overlap_samples"] = span_samples

    # 5. Composition & real-card share checks
    stats = {sname: _summarize_split(rows) for sname, rows in split_map.items()}

    if check_real_share:
        if train_rows and stats["train"]["real_share"] < min_real_share:
            errors.append(
                f"Train real share {stats['train']['real_share']:.4f} < {min_real_share:.2f}"
            )
        if eval_rows and stats["eval"]["real_share"] < min_real_share:
            errors.append(
                f"Eval real share {stats['eval']['real_share']:.4f} < {min_real_share:.2f}"
            )

    if check_eval_counts:
        eval_by_lang = stats["eval"]["by_lang"]
        for lg in SUPPORTED_LANGS:
            got = eval_by_lang.get(lg, 0)
            if got != expected_eval_per_lang:
                errors.append(
                    f"Eval count for lang={lg!r} is {got}, expected {expected_eval_per_lang}"
                )
        if stats["eval"]["eval_dev_domains_count"] == 0 or stats["eval"]["eval_new_domains_count"] == 0:
            errors.append("Eval must contain both 3 E3-Dev domains and 2 new held-out domains")

    checks = {
        "quarantine_zero": len(quarantine_hits) == 0,
        "domain_isolation_zero": not (tv_eval_dom_overlap or bad_train_doms or bad_val_doms or bad_eval_doms),
        "id_disjoint_zero": not (within_dups or id_overlaps),
        "span_disjoint_zero": all(v == 0 for v in span_overlaps.values()),
        "train_real_share_ok": (not check_real_share) or (not train_rows) or (stats["train"]["real_share"] >= min_real_share),
        "eval_real_share_ok": (not check_real_share) or (not eval_rows) or (stats["eval"]["real_share"] >= min_real_share),
        "eval_lang_counts_ok": (not check_eval_counts) or all(
            stats["eval"]["by_lang"].get(lg, 0) == expected_eval_per_lang for lg in SUPPORTED_LANGS
        ),
    }

    return {
        "passed": len(errors) == 0,
        "checks": checks,
        "span_overlaps": span_overlaps,
        "unique_span_counts": {k: len(v) for k, v in split_spans.items()},
        "errors": errors,
        "leaks": leaks,
        "stats": stats,
    }


def verify_staging_dir(staging_dir: Path) -> dict[str, Any]:
    """Verify a pre-GPU staging directory produced by `build_e4_data.py`."""
    train_rows = (
        read_jsonl(staging_dir / "reused_real_train.jsonl")
        + read_jsonl(staging_dir / "real_inputs_train.jsonl")
        + read_jsonl(staging_dir / "proc_train_candidates.jsonl")
    )
    val_rows = (
        read_jsonl(staging_dir / "real_inputs_val.jsonl")
        + read_jsonl(staging_dir / "proc_val_candidates.jsonl")
    )
    eval_rows = (
        read_jsonl(staging_dir / "reused_real_eval.jsonl")
        + read_jsonl(staging_dir / "real_inputs_eval.jsonl")
        + read_jsonl(staging_dir / "proc_eval.jsonl")
    )
    return verify_e4_splits(
        train_rows,
        val_rows,
        eval_rows,
        min_real_share=0.30,
        expected_eval_per_lang=1000,
        check_real_share=True,
        check_eval_counts=True,
    )


def freeze_e4_eval(
    *,
    freeze_dir: Path,
    reused_eval_path: Path,
    real_eval_path: Path,
    proc_eval_path: Path,
    train_paths: list[Path] | None = None,
    val_paths: list[Path] | None = None,
) -> dict[str, Any]:
    """Assemble, anti-leakage-verify, and freeze `E4-Eval` (`6,000` cards + `manifest.sha256`).

    STRICT IMMUTABILITY (`AGENTS.md` Rule 8): raises `FileExistsError` if `freeze_dir`
    already contains `manifest.sha256` or `e4_eval.jsonl`.
    """
    if (freeze_dir / "manifest.sha256").exists() or (freeze_dir / "e4_eval.jsonl").exists():
        raise FileExistsError(
            f"Refusing to overwrite already-frozen E4-Eval directory: {freeze_dir}"
        )

    reused_eval = read_jsonl(reused_eval_path)
    real_eval = read_jsonl(real_eval_path)
    proc_eval = read_jsonl(proc_eval_path)

    eval_rows = reused_eval + real_eval + proc_eval
    eval_rows.sort(
        key=lambda r: (
            str(r.get("lang") or ""),
            str(r.get("domain") or ""),
            str(r.get("source_kind") or ""),
            str(r.get("card_id") or r.get("case_id") or ""),
        )
    )

    train_rows: list[dict[str, Any]] = []
    for p in train_paths or []:
        train_rows.extend(read_jsonl(p))
    val_rows: list[dict[str, Any]] = []
    for p in val_paths or []:
        val_rows.extend(read_jsonl(p))

    report = verify_e4_splits(
        train_rows,
        val_rows,
        eval_rows,
        min_real_share=0.30,
        expected_eval_per_lang=1000,
        check_real_share=True,
        check_eval_counts=True,
    )
    if not report["passed"]:
        raise ValueError(
            f"Cannot freeze E4-Eval: anti-leakage / composition checks failed: {report['errors']}"
        )

    freeze_dir.mkdir(parents=True, exist_ok=True)
    eval_path = freeze_dir / "e4_eval.jsonl"
    summary_path = freeze_dir / "e4_eval_summary.json"
    readme_path = freeze_dir / "README.md"
    manifest_path = freeze_dir / "manifest.sha256"

    write_jsonl(eval_path, eval_rows)

    summary_payload = {
        "dataset": "mneme-d1-e4-eval-v0",
        "protocol": "protocols/E4-writer-lora-2026-12-05.md",
        "sources": {
            "reused_real_eval": len(reused_eval),
            "real_eval": len(real_eval),
            "proc_eval": len(proc_eval),
        },
        "verification": {
            "passed": report["passed"],
            "checks": report["checks"],
            "span_overlaps": report["span_overlaps"],
            "eval_stats": report["stats"]["eval"],
        },
    }
    summary_path.write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    ev_st = report["stats"]["eval"]
    readme_text = (
        "# `e4_eval_v0` — Замороженный набор оценки пишущей модели (Этап Э4)\n\n"
        "> **ЗАМОРОЖЕНО (Правило 8 `AGENTS.md`):** файлы в этом каталоге нельзя изменять, "
        "перезаписывать или использовать для обучения LoRA (`Э4-C`).\n\n"
        "## Состав\n"
        f"- **Всего карточек:** `{ev_st['total']}` (`1 000` на каждый из 6 языков: `en, ru, es, de, fr, zh`).\n"
        f"- **Реальные измерения `elephant-1`:** `{ev_st['real_count']}` (`{ev_st['real_share']*100:.1f}%`: "
        f"`{len(reused_eval)}` из `E3_r2/dev_e3` + `{len(real_eval)}` свежих `Э4-B1`).\n"
        f"- **Процедурные карточки:** `{len(proc_eval)}` (`{len(proc_eval)/ev_st['total']*100:.1f}%`).\n"
        f"- **3 held-out домена `E3-Dev`** (`loan_underwriting`, `content_moderation`, `incident_response`): "
        f"`{ev_st['eval_dev_domains_count']}` карточек.\n"
        f"- **2 новых held-out домена** (`patent_screening`, `fleet_maintenance`): "
        f"`{ev_st['eval_new_domains_count']}` карточек.\n"
        "- **Антиутечка (`E4-G0`):** `0` записей карантина `E3-Test`, `0` общих доменов, "
        "`0` общих ID и `0` точных совпадений `span` с `E4-Train` / `E4-Val`.\n\n"
        "## Проверка целостности\n"
        "```bash\n"
        "sha256sum -c manifest.sha256\n"
        "```\n"
    )
    readme_path.write_text(readme_text, encoding="utf-8", newline="\n")

    hashes: dict[str, str] = {}
    for fname in ("README.md", "e4_eval.jsonl", "e4_eval_summary.json"):
        hashes[fname] = sha256_file(freeze_dir / fname)
    manifest_lines = [f"{hashes[fn]}  {fn}" for fn in sorted(hashes.keys())]
    manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8", newline="\n")

    return {
        "freeze_dir": str(freeze_dir).replace("\\", "/"),
        "total_eval_cards": len(eval_rows),
        "sha256": hashes,
        "manifest_path": str(manifest_path).replace("\\", "/"),
        "verification": report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify Stage E4-B anti-leakage (E4-G0) and optionally freeze E4-Eval."
    )
    parser.add_argument("--staging-dir", type=Path, default=None, help="Verify staging directory from build_e4_data.py.")
    parser.add_argument("--train", type=Path, nargs="*", default=[], help="Train JSONL file(s).")
    parser.add_argument("--val", type=Path, nargs="*", default=[], help="Val JSONL file(s).")
    parser.add_argument("--eval", type=Path, nargs="*", default=[], help="Eval JSONL file(s).")
    parser.add_argument("--freeze-eval-dir", type=Path, default=None, help="Freeze E4-Eval into target dir (refuses overwrite).")
    parser.add_argument("--reused-eval", type=Path, default=None, help="Path to reused_real_eval.jsonl for freezing.")
    parser.add_argument("--real-eval", type=Path, default=None, help="Path to measured real_eval.jsonl for freezing.")
    parser.add_argument("--proc-eval", type=Path, default=None, help="Path to proc_eval.jsonl for freezing.")
    args = parser.parse_args()

    if args.freeze_eval_dir is not None:
        if not (args.reused_eval and args.real_eval and args.proc_eval):
            raise SystemExit("--freeze-eval-dir requires --reused-eval, --real-eval, and --proc-eval")
        res = freeze_e4_eval(
            freeze_dir=args.freeze_eval_dir,
            reused_eval_path=args.reused_eval,
            real_eval_path=args.real_eval,
            proc_eval_path=args.proc_eval,
            train_paths=list(args.train),
            val_paths=list(args.val),
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    if args.staging_dir is not None:
        report = verify_staging_dir(args.staging_dir)
    else:
        train_rows = [r for p in args.train for r in read_jsonl(p)]
        val_rows = [r for p in args.val for r in read_jsonl(p)]
        eval_rows = [r for p in args.eval for r in read_jsonl(p)]
        report = verify_e4_splits(train_rows, val_rows, eval_rows)

    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
