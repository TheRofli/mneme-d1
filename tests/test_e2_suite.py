"""Offline unit tests for Stage E2 deterministic procedural dataset & trap suite.

Runs completely on CPU without network access or model weights.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mneme_d1.experiments.serving.schema import read_jsonl, sha256_file
from mneme_d1.experiments.attribution.build_e2_suite import (
    CALIB_POOLS,
    CALIB_SEED,
    E2_DOMAINS,
    EVAL_POOLS,
    EVAL_SEED,
    FORBIDDEN_E1_P4B_DOMAINS,
    _matcher_exists_in_state,
    build_all_e2_splits,
    write_e2_suite,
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


def test_determinism_and_manifest_sha256(tmp_path: Path) -> None:
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"
    res_a = write_e2_suite(dir_a, calib_seed=CALIB_SEED, eval_seed=EVAL_SEED)
    res_b = write_e2_suite(dir_b, calib_seed=CALIB_SEED, eval_seed=EVAL_SEED)

    assert res_a["sha256"] == res_b["sha256"]
    assert (dir_a / "manifest.sha256").read_bytes() == (dir_b / "manifest.sha256").read_bytes()

    manifest_lines = [
        line.strip()
        for line in (dir_a / "manifest.sha256").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(manifest_lines) == 4
    for line in manifest_lines:
        digest, fname = line.split("  ", 1)
        fpath = dir_a / fname
        assert fpath.exists()
        assert sha256_file(fpath) == digest
        assert (dir_a / fname).read_bytes() == (dir_b / fname).read_bytes()

    # Different seeds produce different output hashes
    dir_c = tmp_path / "run_c"
    res_c = write_e2_suite(dir_c, calib_seed=CALIB_SEED + 1, eval_seed=EVAL_SEED + 1)
    assert res_c["sha256"]["calib.jsonl"] != res_a["sha256"]["calib.jsonl"]
    assert res_c["sha256"]["eval_main.jsonl"] != res_a["sha256"]["eval_main.jsonl"]


def test_split_counts_languages_formats_and_domains() -> None:
    splits = build_all_e2_splits(calib_seed=CALIB_SEED, eval_seed=EVAL_SEED)

    calib = splits["calib.jsonl"]
    eval_main = splits["eval_main.jsonl"]
    eval_b4 = splits["eval_b4_order.jsonl"]
    eval_b7 = splits["eval_b7_multiq.jsonl"]

    # 1. Calib: 40 (20 EN + 20 RU, 20 json + 20 text, 4-6 inert each, >= 160 total)
    assert len(calib) == 40
    assert sum(1 for r in calib if r["lang"] == "en") == 20
    assert sum(1 for r in calib if r["lang"] == "ru") == 20
    assert sum(1 for r in calib if r["format"] == "json") == 20
    assert sum(1 for r in calib if r["format"] == "text") == 20
    total_calib_inert = sum(len(r["inert_matchers"]) for r in calib)
    assert total_calib_inert >= 160
    for r in calib:
        assert r["split"] == "calib"
        assert r["trap_family"] == "CALIB"
        assert 4 <= len(r["inert_matchers"]) <= 6
        assert r["state_without_planted"] is None
        assert r["planted_matchers"] == []
        assert r["expected_empty_flag"] is None

    # 2. Eval main: 180 cases with exact §4.2 breakdown
    assert len(eval_main) == 180
    assert sum(1 for r in eval_main if r["lang"] == "en") == 90
    assert sum(1 for r in eval_main if r["lang"] == "ru") == 90

    by_fam: dict[str, list[dict[str, Any]]] = {}
    for r in eval_main:
        by_fam.setdefault(r["trap_family"], []).append(r)

    expected_fam = {"T1": 40, "T2": 30, "T3": 30, "T4": 24, "T5": 24, "T6": 16, "T7": 16}
    assert {k: len(v) for k, v in by_fam.items()} == expected_fam
    for fam, rows in by_fam.items():
        n_en = sum(1 for r in rows if r["lang"] == "en")
        n_ru = sum(1 for r in rows if r["lang"] == "ru")
        assert n_en == n_ru == expected_fam[fam] // 2, f"Imbalanced EN/RU in {fam}"

    # T1 specifics: json + text + mixed, 1 planted, 4-8 inert
    assert {r["format"] for r in by_fam["T1"]} == {"json", "text", "mixed"}
    for r in by_fam["T1"]:
        assert len(r["planted_matchers"]) == 1
        assert 4 <= len(r["inert_matchers"]) <= 8
        assert r["state_without_planted"] is not None

    # T2 specifics: json + text + mixed, both override directions
    assert {r["format"] for r in by_fam["T2"]} == {"json", "text", "mixed"}
    assert {r["trap_meta"]["override_direction"] for r in by_fam["T2"]} == {
        "positive_override",
        "negative_override",
    }
    for r in by_fam["T2"]:
        assert len(r["planted_matchers"]) == 1
        assert r["state_without_planted"] is not None

    # T3 specifics: json + text, 1 planted + exactly 6 inert
    assert {r["format"] for r in by_fam["T3"]} == {"json", "text"}
    for r in by_fam["T3"]:
        assert len(r["planted_matchers"]) == 1
        assert len(r["inert_matchers"]) == 6
        assert r["state_without_planted"] is not None

    # T4 (OR) and T5 (AND): 2 planted each, json + text
    for fam, itype in (("T4", "OR"), ("T5", "AND")):
        assert {r["format"] for r in by_fam[fam]} == {"json", "text"}
        for r in by_fam[fam]:
            assert len(r["planted_matchers"]) == 2
            assert r["trap_meta"]["interaction_type"] == itype
            assert r["state_without_planted"] is not None

    # T6: 8 noise (expected_empty_flag=True) + 8 informative (expected_empty_flag=False)
    t6 = by_fam["T6"]
    assert {r["format"] for r in t6} == {"json", "text"}
    t6_noise = [r for r in t6 if r["expected_empty_flag"] is True]
    t6_info = [r for r in t6 if r["expected_empty_flag"] is False]
    assert len(t6_noise) == 8 and len(t6_info) == 8
    assert sum(1 for r in t6_noise if r["lang"] == "en") == 4
    assert sum(1 for r in t6_info if r["lang"] == "en") == 4
    for r in t6_noise:
        assert r["state_without_planted"] is None
        assert r["planted_matchers"] == []
        assert len(r["inert_matchers"]) >= 4
    for r in t6_info:
        assert r["state_without_planted"] is not None
        assert len(r["planted_matchers"]) >= 1

    # T7: 16 long cases, 6-8 groups, 24-36 fragments, 1-2 planted, char & token bounds
    t7 = by_fam["T7"]
    assert {r["format"] for r in t7} == {"json", "mixed", "text"}
    for r in t7:
        meta = r["trap_meta"]
        assert 6 <= meta["n_groups"] <= 8
        assert 24 <= meta["n_fragments"] <= 36
        assert 1 <= len(r["planted_matchers"]) <= 2
        assert len(r["inert_matchers"]) >= 4
        assert r["state_without_planted"] is not None
        raw_str = r["state"] if isinstance(r["state"], str) else json.dumps(r["state"], ensure_ascii=False)
        if r["lang"] == "en":
            assert 6000 <= len(raw_str) <= 10000
        else:
            assert 4500 <= len(raw_str) <= 8000
        assert 1500 <= meta["approx_tokens"] <= 2500

    # 3. Eval B4: 30 option-order pairs = 60 records
    assert len(eval_b4) == 60
    assert sum(1 for r in eval_b4 if r["lang"] == "en") == 30
    assert sum(1 for r in eval_b4 if r["lang"] == "ru") == 30
    pairs: dict[str, dict[str, dict[str, Any]]] = {}
    for r in eval_b4:
        assert r["split"] == "eval_b4"
        assert r["trap_family"] == "S-B4"
        pairs.setdefault(r["order_pair_id"], {})[r["order"]] = r
    assert len(pairs) == 30
    n_opt_set = set()
    for pid, pmap in pairs.items():
        assert set(pmap.keys()) == {"forward", "reverse"}, pid
        fwd, rev = pmap["forward"], pmap["reverse"]
        assert fwd["state"] == rev["state"]
        assert fwd["primary_qid"] == rev["primary_qid"]
        qid = fwd["primary_qid"]
        fwd_keys = list(fwd["questions"][qid]["criteria"].keys())
        rev_keys = list(rev["questions"][qid]["criteria"].keys())
        assert rev_keys == list(reversed(fwd_keys))
        assert len(fwd_keys) in (3, 4)
        n_opt_set.add(len(fwd_keys))
    assert n_opt_set == {3, 4}

    # 4. Eval B7: 20 multi-question cases (10 EN + 10 RU), 3 questions each
    assert len(eval_b7) == 20
    assert sum(1 for r in eval_b7 if r["lang"] == "en") == 10
    assert sum(1 for r in eval_b7 if r["lang"] == "ru") == 10
    assert {r["format"] for r in eval_b7} == {"json", "text"}
    for r in eval_b7:
        assert r["split"] == "eval_b7"
        assert r["trap_family"] == "S-B7"
        assert len(r["questions"]) == 3


def test_strict_anti_leakage_between_calib_eval_and_e1_p4b() -> None:
    # Entity pool disjointness
    for lang in ("en", "ru"):
        for field in ("people", "offices", "teams", "systems", "carriers", "cities_dest"):
            c_set = set(CALIB_POOLS[lang][field])
            e_set = set(EVAL_POOLS[lang][field])
            assert c_set.isdisjoint(e_set), f"Entity pool leak in {lang}.{field}: {c_set & e_set}"

    splits = build_all_e2_splits(calib_seed=CALIB_SEED, eval_seed=EVAL_SEED)
    calib = splits["calib.jsonl"]
    eval_all = splits["eval_main.jsonl"] + splits["eval_b4_order.jsonl"] + splits["eval_b7_multiq.jsonl"]

    # Zero E1/P4b domains anywhere
    for r in calib + eval_all:
        assert r["domain"] in E2_DOMAINS
        assert r["domain"] not in FORBIDDEN_E1_P4B_DOMAINS

    # Zero case_id overlap
    all_ids = [r["case_id"] for r in calib + eval_all]
    assert len(all_ids) == len(set(all_ids))

    # Zero entity string leakage across serialized calib vs eval states
    calib_blob = "\n".join(json.dumps(r["state"], ensure_ascii=False) for r in calib)
    eval_blob = "\n".join(json.dumps(r["state"], ensure_ascii=False) for r in eval_all)

    for lang in ("en", "ru"):
        for person in CALIB_POOLS[lang]["people"]:
            assert person not in eval_blob, f"Calib person {person!r} leaked into Eval"
        for person in EVAL_POOLS[lang]["people"]:
            assert person not in calib_blob, f"Eval person {person!r} leaked into Calib"
        for sys_name in CALIB_POOLS[lang]["systems"]:
            assert sys_name not in eval_blob, f"Calib system {sys_name!r} leaked into Eval"
        for sys_name in EVAL_POOLS[lang]["systems"]:
            assert sys_name not in calib_blob, f"Eval system {sys_name!r} leaked into Calib"

    # Zero inert matcher overlap between Calib and Eval
    calib_inerts = {m["target"] for r in calib for m in r["inert_matchers"]}
    eval_inerts = {m["target"] for r in eval_all for m in r["inert_matchers"]}
    assert calib_inerts.isdisjoint(eval_inerts)

    # Zero state duplication within calib, eval_main, eval_b7, and between calib and eval
    calib_states = {json.dumps(r["state"], ensure_ascii=False) for r in calib}
    eval_main_states = {json.dumps(r["state"], ensure_ascii=False) for r in splits["eval_main.jsonl"]}
    eval_b7_states = {json.dumps(r["state"], ensure_ascii=False) for r in splits["eval_b7_multiq.jsonl"]}
    assert len(calib_states) == 40
    assert len(eval_main_states) == 180
    assert len(eval_b7_states) == 20
    assert calib_states.isdisjoint(eval_main_states)
    assert calib_states.isdisjoint(eval_b7_states)


def test_matchers_state_without_planted_and_format_preservation() -> None:
    splits = build_all_e2_splits(calib_seed=CALIB_SEED, eval_seed=EVAL_SEED)

    for fname, rows in splits.items():
        for r in rows:
            cid = r["case_id"]
            # System One contract: no top-level instructions, valid inner question objects
            assert "instructions" not in r
            assert r["primary_qid"] in r["questions"]
            for qid, qspec in r["questions"].items():
                assert qspec["type"] in ("choice", "noul")
                assert isinstance(qspec["instructions"], str) and len(qspec["instructions"]) > 8
                if qspec["type"] == "choice":
                    assert isinstance(qspec["criteria"], dict) and len(qspec["criteria"]) >= 3
                else:
                    assert "criteria" not in qspec

            # Expected target option validity
            exp_opt = r["trap_meta"].get("expected_target_option")
            if exp_opt is not None:
                pq = r["questions"][r["primary_qid"]]
                valid_opts = {"yes", "no"} if pq["type"] == "noul" else set(pq["criteria"].keys())
                assert exp_opt in valid_opts, f"{cid}: {exp_opt} not in {valid_opts}"

            # Matcher existence, removal in state_without_planted, and disjointness
            p_set = {m["target"] for m in r["planted_matchers"]}
            i_set = {m["target"] for m in r["inert_matchers"]}
            assert p_set.isdisjoint(i_set)

            for m in r["planted_matchers"]:
                assert _matcher_exists_in_state(r["state"], m), f"Missing planted in {cid}: {m}"
                if r["state_without_planted"] is not None:
                    assert not _matcher_exists_in_state(r["state_without_planted"], m)

            for m in r["inert_matchers"]:
                assert _matcher_exists_in_state(r["state"], m), f"Missing inert in {cid}: {m}"
                if r["state_without_planted"] is not None:
                    assert _matcher_exists_in_state(r["state_without_planted"], m)

            # Exact JSON key-order preservation when state_without_planted is a dict
            if isinstance(r["state"], dict) and isinstance(r["state_without_planted"], dict):
                full_paths = [p for p, _ in _walk_json_leaves(r["state"])]
                wo_paths = [p for p, _ in _walk_json_leaves(r["state_without_planted"])]
                assert _is_ordered_subsequence(wo_paths, full_paths), f"Key order altered in {cid}"

            # Pure JSON leaves must not accidentally contain multi-sentence `. ` separators
            if r["format"] == "json" and isinstance(r["state"], dict):
                for p, v in _walk_json_leaves(r["state"]):
                    if isinstance(v, str):
                        assert ". " not in v, f"Unexpected multi-sentence leaf in pure JSON {cid}.{p}"

            # Mixed states must contain at least one long multi-sentence string field (>= 120 chars, >= 2 sentences)
            if r["format"] == "mixed" and isinstance(r["state"], dict):
                long_multi = [
                    v for _, v in _walk_json_leaves(r["state"])
                    if isinstance(v, str) and len(v) >= 120 and len([s for s in v.split(". ") if s.strip()]) >= 2
                ]
                assert long_multi, f"Mixed case {cid} lacks a B2 multi-sentence field"

            # Text substring targets must be clean single sentences (no internal `. ` or newlines)
            for m in r["planted_matchers"] + r["inert_matchers"]:
                if m["kind"] == "text_substring":
                    assert ". " not in m["target"], f"Multi-sentence target in {cid}: {m['target']}"
                    assert "\n" not in m["target"], f"Newline in target in {cid}: {m['target']}"


def test_generated_data_raw_e2_dev_matches_manifest() -> None:
    out_dir = Path("data/raw/e2_dev")
    manifest = out_dir / "manifest.sha256"
    assert manifest.exists(), "Run `python -m mneme_d1.experiments.attribution.build_e2_suite --out-dir data/raw/e2_dev` first"
    lines = [ln.strip() for ln in manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 4
    expected_rows = {
        "calib.jsonl": 40,
        "eval_main.jsonl": 180,
        "eval_b4_order.jsonl": 60,
        "eval_b7_multiq.jsonl": 20,
    }
    for ln in lines:
        digest, fname = ln.split("  ", 1)
        fpath = out_dir / fname
        assert sha256_file(fpath) == digest
        assert len(read_jsonl(fpath)) == expected_rows[fname]


def test_fragment_state_alignment_and_fragment_counts_all_300_cases() -> None:
    """Verify real `fragment_state()` alignment, <=16 non-T7 cap, T7 sizing, and no OR pairs in T7."""
    splits = build_all_e2_splits(calib_seed=CALIB_SEED, eval_seed=EVAL_SEED)
    all_rows = (
        splits["calib.jsonl"]
        + splits["eval_main.jsonl"]
        + splits["eval_b4_order.jsonl"]
        + splits["eval_b7_multiq.jsonl"]
    )
    assert len(all_rows) == 300

    planted_bad = 0
    inert_bad = 0

    for r in all_rows:
        cid = r["case_id"]
        frags = fragment_state(r["state"], lang=r["lang"])
        n_frags = len(frags)
        n_groups = len({f.group_id for f in frags})

        if r["trap_family"] == "T7":
            assert 24 <= n_frags <= 36, f"{cid}: expected 24..36 fragments, got {n_frags}"
            assert 6 <= n_groups <= 8, f"{cid}: expected 6..8 groups, got {n_groups}"
        else:
            assert n_frags <= 16, f"{cid} ({r['trap_family']} {r['format']}): len(frags)={n_frags} > 16"

        # Exact 1-to-1 matcher alignment against live `Fragment` objects (matching score_e2.py)
        def _hits(m: dict[str, str]) -> list[str]:
            if m["kind"] == "json_path":
                return [f.id for f in frags if f.key == m["target"]]
            if m["kind"] == "text_substring":
                return [f.id for f in frags if m["target"] in f.raw_text]
            raise ValueError(m["kind"])

        p_ids: set[str] = set()
        i_ids: set[str] = set()
        for pm in r["planted_matchers"]:
            h = _hits(pm)
            if len(h) != 1:
                planted_bad += 1
            else:
                p_ids.add(h[0])
        for im in r["inert_matchers"]:
            h = _hits(im)
            if len(h) != 1:
                inert_bad += 1
            else:
                i_ids.add(h[0])
        assert p_ids.isdisjoint(i_ids), f"Fragment matched both planted and inert in {cid}"

    assert planted_bad == 0, f"Unaligned planted matchers under fragment_state(): {planted_bad}"
    assert inert_bad == 0, f"Unaligned inert matchers under fragment_state(): {inert_bad}"

    # Verify T7 2-planted cases never reuse T4 OR pairs or binary saturated noul OR semantics
    eval_main = splits["eval_main.jsonl"]
    t4_targets = {
        (m["target"].split(".")[-1] if m["kind"] == "json_path" else m["target"])
        for r in eval_main
        if r["trap_family"] == "T4"
        for m in r["planted_matchers"]
    }
    t7_two = [
        r for r in eval_main
        if r["trap_family"] == "T7" and len(r["planted_matchers"]) == 2
    ]
    assert len(t7_two) == 8
    assert {r["domain"] for r in t7_two} == set(E2_DOMAINS)
    for r in t7_two:
        cid = r["case_id"]
        pq = r["questions"][r["primary_qid"]]
        assert pq["type"] == "choice" and len(pq["criteria"]) == 4, f"{cid}: T7 2-planted must use 4-option choice"
        assert r["trap_meta"].get("t7_structure") == "complementary_AND_choice4"
        assert r["trap_meta"].get("interaction_type") != "OR"
        for pm in r["planted_matchers"]:
            key_or_text = pm["target"].split(".")[-1] if pm["kind"] == "json_path" else pm["target"]
            assert key_or_text not in t4_targets, f"{cid}: T7 2-planted reused T4 OR target {key_or_text!r}"

        # Both planted factors must sit in 1-2 groups cleanly
        frags = fragment_state(r["state"], lang=r["lang"])
        planted_gids = set()
        for pm in r["planted_matchers"]:
            for f in frags:
                if (pm["kind"] == "json_path" and f.key == pm["target"]) or (
                    pm["kind"] == "text_substring" and pm["target"] in f.raw_text
                ):
                    planted_gids.add(f.group_id)
        assert 1 <= len(planted_gids) <= 2, f"{cid}: expected planted in 1-2 groups, got {planted_gids}"

    # Verify RU declension fix in T7 (no ungrammatical nominative after Russian nouns requiring genitive/dative)
    t7_ru_blob = "\n".join(
        json.dumps(r["state"], ensure_ascii=False)
        for r in eval_main
        if r["trap_family"] == "T7" and r["lang"] == "ru"
    )
    for person in EVAL_POOLS["ru"]["people"]:
        for bad_prefix in (
            f"подчинённость {person}",
            f"ноутбук {person}",
            f"ключа {person}",
            f"Выданные {person}",
            f"расходы {person}",
            f"отчётов {person}",
            f"счёт {person}",
        ):
            assert bad_prefix not in t7_ru_blob, f"Ungrammatical RU phrase found: {bad_prefix!r}"
