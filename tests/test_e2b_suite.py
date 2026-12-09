"""Offline unit tests for Stage E2b multilingual (6-language) procedural dataset & trap suite.

Runs completely on CPU without network access or model weights.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mneme_d1.experiments.serving.schema import read_jsonl, sha256_file
from mneme_d1.experiments.attribution.build_e2_suite import CALIB_POOLS as E2_CALIB_POOLS
from mneme_d1.experiments.attribution.build_e2_suite import EVAL_POOLS as E2_EVAL_POOLS
from mneme_d1.experiments.attribution.build_e2_suite import build_all_e2_splits
from mneme_d1.experiments.attribution_multilingual.build_e2b_suite import (
    CALIB_E2B_POOLS,
    CALIB_E2B_SEED,
    E2B_DOMAINS,
    E2B_LANGS,
    EVAL_E2B_POOLS,
    EVAL_E2B_SEED,
    FORBIDDEN_DOMAINS,
    _matcher_exists_in_state,
    build_all_e2b_splits,
    write_e2b_suite,
)
from mneme_d1.measure.fragments import fragment_state


def _walk_json_leaves(obj: Any, prefix: str = "") -> list[tuple[str, Any]]:
    if isinstance(obj, dict):
        out: list[tuple[str, Any]] = []
        for k, v in obj.items():
            p = f"{prefix}.{k}" if prefix else k
            out.extend(_walk_json_leaves(v, p))
        return out
    return [(prefix, obj)]


def _is_ordered_subsequence(sub: list[str], full: list[str]) -> bool:
    it = iter(full)
    return all(item in it for item in sub)


def test_e2b_determinism_and_manifest_sha256(tmp_path: Path) -> None:
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"
    res_a = write_e2b_suite(dir_a, calib_seed=CALIB_E2B_SEED, eval_seed=EVAL_E2B_SEED)
    res_b = write_e2b_suite(dir_b, calib_seed=CALIB_E2B_SEED, eval_seed=EVAL_E2B_SEED)

    assert res_a["sha256"] == res_b["sha256"]
    assert (dir_a / "manifest.sha256").read_bytes() == (dir_b / "manifest.sha256").read_bytes()

    lines = [
        ln.strip()
        for ln in (dir_a / "manifest.sha256").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(lines) == 2
    for ln in lines:
        digest, fname = ln.split("  ", 1)
        assert sha256_file(dir_a / fname) == digest
        assert (dir_a / fname).read_bytes() == (dir_b / fname).read_bytes()

    # Different seeds produce different outputs
    dir_c = tmp_path / "run_c"
    res_c = write_e2b_suite(dir_c, calib_seed=CALIB_E2B_SEED + 1, eval_seed=EVAL_E2B_SEED + 1)
    assert res_c["sha256"]["calib_e2b.jsonl"] != res_a["sha256"]["calib_e2b.jsonl"]
    assert res_c["sha256"]["eval_e2b.jsonl"] != res_a["sha256"]["eval_e2b.jsonl"]


def test_e2b_exact_counts_6_languages_and_family_breakdowns() -> None:
    splits = build_all_e2b_splits(calib_seed=CALIB_E2B_SEED, eval_seed=EVAL_E2B_SEED)
    calib = splits["calib_e2b.jsonl"]
    ev = splits["eval_e2b.jsonl"]

    # 1. Calib: 240 cases = 40 x 6 languages, 20 json + 20 text per lang, 8 inert each = 1,920 total
    assert len(calib) == 240
    assert sum(len(r["inert_matchers"]) for r in calib) == 1920
    for lang in E2B_LANGS:
        sub = [r for r in calib if r["lang"] == lang]
        assert len(sub) == 40
        assert sum(1 for r in sub if r["format"] == "json") == 20
        assert sum(1 for r in sub if r["format"] == "text") == 20
        assert {r["domain"] for r in sub} == set(E2B_DOMAINS)
        for r in sub:
            assert r["split"] == "calib_e2b"
            assert r["trap_family"] == "CALIB"
            assert len(r["inert_matchers"]) == 8
            assert r["state_without_planted"] is None
            assert r["planted_matchers"] == []

    # 2. Eval: 252 cases = 42 x 6 languages with exact per-language & total counts
    assert len(ev) == 252
    expected_per_lang = {
        "T1": 12,
        "T2": 6,
        "T3": 8,
        "T4": 4,
        "T5_AND": 4,
        "T5_MULTI": 4,
        "T7": 4,
    }
    for lang in E2B_LANGS:
        sub = [r for r in ev if r["lang"] == lang]
        assert len(sub) == 42
        by_fam: dict[str, list[dict[str, Any]]] = {}
        for r in sub:
            by_fam.setdefault(r["trap_family"], []).append(r)
        assert {k: len(v) for k, v in by_fam.items()} == expected_per_lang

        # T1: json+text+mixed, 1 planted, 6 inert -> 72 inert per lang (432 total)
        assert {r["format"] for r in by_fam["T1"]} == {"json", "text", "mixed"}
        for r in by_fam["T1"]:
            assert len(r["planted_matchers"]) == 1
            assert len(r["inert_matchers"]) == 6
            assert r["state_without_planted"] is not None

        # T2: json+text+mixed, 3 positive_override + 3 negative_override
        assert {r["format"] for r in by_fam["T2"]} == {"json", "text", "mixed"}
        assert sum(1 for r in by_fam["T2"] if r["trap_meta"]["override_direction"] == "positive_override") == 3
        assert sum(1 for r in by_fam["T2"] if r["trap_meta"]["override_direction"] == "negative_override") == 3

        # T3: json+text, 1 planted, 6 inert -> 48 inert per lang (288 total)
        assert {r["format"] for r in by_fam["T3"]} == {"json", "text"}
        for r in by_fam["T3"]:
            assert len(r["planted_matchers"]) == 1
            assert len(r["inert_matchers"]) == 6

        # T4: redundant OR, 2 planted
        assert {r["format"] for r in by_fam["T4"]} == {"json", "text"}
        for r in by_fam["T4"]:
            assert len(r["planted_matchers"]) == 2
            assert r["trap_meta"]["interaction_type"] == "OR"

        # T5_AND: conjunctive AND on choice4, 2 planted
        assert {r["format"] for r in by_fam["T5_AND"]} == {"json", "text"}
        for r in by_fam["T5_AND"]:
            assert len(r["planted_matchers"]) == 2
            assert r["trap_meta"]["interaction_type"] == "AND"
            assert r["questions"][r["primary_qid"]]["type"] == "choice"

        # T5_MULTI: 3-4 additive planted + 4-5 inert on choice4
        assert {r["format"] for r in by_fam["T5_MULTI"]} == {"json", "text"}
        multi_p_counts = [len(r["planted_matchers"]) for r in by_fam["T5_MULTI"]]
        assert sorted(multi_p_counts) == [3, 3, 4, 4]
        for r in by_fam["T5_MULTI"]:
            assert 4 <= len(r["inert_matchers"]) <= 5
            assert r["trap_meta"]["interaction_type"] == "MULTI_ADDITIVE"
            assert r["questions"][r["primary_qid"]]["type"] == "choice"

        # T7: 4 cases (2 json + 1 mixed + 1 text), choice4 ONLY, 2x 1-planted + 2x complementary-AND 2-planted
        assert {r["format"] for r in by_fam["T7"]} == {"json", "mixed", "text"}
        assert sorted(len(r["planted_matchers"]) for r in by_fam["T7"]) == [1, 1, 2, 2]
        for r in by_fam["T7"]:
            pq = r["questions"][r["primary_qid"]]
            assert pq["type"] == "choice" and len(pq["criteria"]) == 4
            assert 26 <= r["trap_meta"]["n_fragments"] <= 35
            assert 6 <= r["trap_meta"]["n_groups"] <= 8
            assert 1200 <= r["trap_meta"]["approx_tokens"] <= 2400

    assert sum(len(r["inert_matchers"]) for r in ev if r["trap_family"] in ("T1", "T3")) == 720


def test_e2b_strict_anti_leakage_vs_calib_eval_and_stage_e2() -> None:
    # 1. Pool disjointness: E2b-Calib vs E2b-Eval across all 6 languages
    for lang in E2B_LANGS:
        for field in ("people", "offices", "teams", "systems", "carriers", "cities_dest"):
            c_set = set(CALIB_E2B_POOLS[lang][field])
            e_set = set(EVAL_E2B_POOLS[lang][field])
            assert c_set.isdisjoint(e_set), f"E2b pool overlap in {lang}.{field}: {c_set & e_set}"

    # 2. Pool disjointness vs Stage E2 (EN & RU)
    for lang in ("en", "ru"):
        for field in ("people", "offices", "teams", "systems", "carriers", "cities_dest"):
            e2_all = set(E2_CALIB_POOLS[lang][field]) | set(E2_EVAL_POOLS[lang][field])
            e2b_all = set(CALIB_E2B_POOLS[lang][field]) | set(EVAL_E2B_POOLS[lang][field])
            assert e2_all.isdisjoint(e2b_all), f"Stage E2 vs E2b entity leak in {lang}.{field}: {e2_all & e2b_all}"

    e2b_splits = build_all_e2b_splits(calib_seed=CALIB_E2B_SEED, eval_seed=EVAL_E2B_SEED)
    e2_splits = build_all_e2_splits()

    e2b_calib = e2b_splits["calib_e2b.jsonl"]
    e2b_eval = e2b_splits["eval_e2b.jsonl"]
    e2_all_rows = [row for rows in e2_splits.values() for row in rows]

    # Zero E1/P4b domains
    for r in e2b_calib + e2b_eval:
        assert r["domain"] in E2B_DOMAINS
        assert r["domain"] not in FORBIDDEN_DOMAINS

    # Zero case_id overlap across E2 + E2b
    e2_ids = {r["case_id"] for r in e2_all_rows}
    e2b_ids = {r["case_id"] for r in e2b_calib + e2b_eval}
    assert len(e2b_ids) == 492
    assert e2_ids.isdisjoint(e2b_ids)

    # Zero inert target overlap between E2b-Calib, E2b-Eval, and Stage E2
    e2b_calib_inerts = {m["target"] for r in e2b_calib for m in r["inert_matchers"]}
    e2b_eval_inerts = {m["target"] for r in e2b_eval for m in r["inert_matchers"]}
    e2_inerts = {m["target"] for r in e2_all_rows for m in r["inert_matchers"]}
    assert e2b_calib_inerts.isdisjoint(e2b_eval_inerts)
    assert e2b_calib_inerts.isdisjoint(e2_inerts)
    assert e2b_eval_inerts.isdisjoint(e2_inerts)

    # Zero entity string leakage between E2b-Calib and E2b-Eval serialized blobs
    calib_blob = "\n".join(json.dumps(r["state"], ensure_ascii=False) for r in e2b_calib)
    eval_blob = "\n".join(json.dumps(r["state"], ensure_ascii=False) for r in e2b_eval)
    assert "CLB-" not in calib_blob and "CLB-" not in eval_blob
    assert "EVL-" not in calib_blob and "EVL-" not in eval_blob
    assert "E2B-" not in calib_blob
    assert "C2B-" not in eval_blob
    for lang in E2B_LANGS:
        for person in CALIB_E2B_POOLS[lang]["people"]:
            assert person not in eval_blob, f"Calib person {person!r} leaked into Eval"
        for person in EVAL_E2B_POOLS[lang]["people"]:
            assert person not in calib_blob, f"Eval person {person!r} leaked into Calib"

    # 100% unique states within calib_e2b and eval_e2b and zero overlap
    calib_states = {json.dumps(r["state"], ensure_ascii=False) for r in e2b_calib}
    eval_states = {json.dumps(r["state"], ensure_ascii=False) for r in e2b_eval}
    assert len(calib_states) == 240
    assert len(eval_states) == 252
    assert calib_states.isdisjoint(eval_states)


def test_e2b_live_fragment_state_alignment_all_492_cases_all_6_langs() -> None:
    """Verify `mneme_d1.measure.fragments.fragment_state()` across all 492 cases (en, ru, es, de, fr, zh)."""
    splits = build_all_e2b_splits(calib_seed=CALIB_E2B_SEED, eval_seed=EVAL_E2B_SEED)
    all_rows = splits["calib_e2b.jsonl"] + splits["eval_e2b.jsonl"]
    assert len(all_rows) == 492

    planted_bad = 0
    inert_bad = 0

    t4_targets = {
        (m["target"].split(".")[-1] if m["kind"] == "json_path" else m["target"])
        for r in splits["eval_e2b.jsonl"]
        if r["trap_family"] == "T4"
        for m in r["planted_matchers"]
    }

    for r in all_rows:
        cid = r["case_id"]
        assert "instructions" not in r
        frags = fragment_state(r["state"], lang=r["lang"])
        n_frags = len(frags)
        n_groups = len({f.group_id for f in frags})

        if r["trap_family"] == "T7":
            assert 26 <= n_frags <= 35, f"{cid}: expected 26..35 frags, got {n_frags}"
            assert 6 <= n_groups <= 8, f"{cid}: expected 6..8 groups, got {n_groups}"
            if len(r["planted_matchers"]) == 2:
                assert r["trap_meta"]["t7_structure"] == "complementary_AND_choice4"
                for pm in r["planted_matchers"]:
                    key_or_txt = pm["target"].split(".")[-1] if pm["kind"] == "json_path" else pm["target"]
                    assert key_or_txt not in t4_targets, f"{cid}: T7 2-planted reused T4 OR target"
        else:
            assert n_frags <= 16, f"{cid} ({r['trap_family']} {r['lang']} {r['format']}): len(frags)={n_frags} > 16"

        # Exact 1-to-1 matcher alignment against live Fragment objects
        p_ids: set[str] = set()
        i_ids: set[str] = set()
        for pm in r["planted_matchers"]:
            assert _matcher_exists_in_state(r["state"], pm)
            if r["state_without_planted"] is not None:
                assert not _matcher_exists_in_state(r["state_without_planted"], pm)
            hits = [
                f.id for f in frags
                if (pm["kind"] == "json_path" and f.key == pm["target"])
                or (pm["kind"] == "text_substring" and pm["target"] in f.raw_text)
            ]
            if len(hits) != 1:
                planted_bad += 1
            else:
                p_ids.add(hits[0])

        for im in r["inert_matchers"]:
            assert _matcher_exists_in_state(r["state"], im)
            if r["state_without_planted"] is not None:
                assert _matcher_exists_in_state(r["state_without_planted"], im)
            hits = [
                f.id for f in frags
                if (im["kind"] == "json_path" and f.key == im["target"])
                or (im["kind"] == "text_substring" and im["target"] in f.raw_text)
            ]
            if len(hits) != 1:
                inert_bad += 1
            else:
                i_ids.add(hits[0])

        assert p_ids.isdisjoint(i_ids), f"Fragment matched both planted and inert in {cid}"

        # Key-order preservation in state_without_planted for JSON / mixed
        if isinstance(r["state"], dict) and isinstance(r["state_without_planted"], dict):
            full_paths = [p for p, _ in _walk_json_leaves(r["state"])]
            wo_paths = [p for p, _ in _walk_json_leaves(r["state_without_planted"])]
            assert _is_ordered_subsequence(wo_paths, full_paths), f"Key order broken in {cid}"

    assert planted_bad == 0, f"Unaligned planted matchers: {planted_bad}"
    assert inert_bad == 0, f"Unaligned inert matchers: {inert_bad}"


def test_generated_data_raw_e2b_dev_matches_manifest() -> None:
    out_dir = Path("data/raw/e2b_dev")
    manifest = out_dir / "manifest.sha256"
    assert manifest.exists(), "Run `python -m mneme_d1.experiments.attribution_multilingual.build_e2b_suite --out-dir data/raw/e2b_dev` first"
    lines = [ln.strip() for ln in manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 2
    expected_rows = {"calib_e2b.jsonl": 240, "eval_e2b.jsonl": 252}
    for ln in lines:
        digest, fname = ln.split("  ", 1)
        fpath = out_dir / fname
        assert sha256_file(fpath) == digest
        assert len(read_jsonl(fpath)) == expected_rows[fname]
