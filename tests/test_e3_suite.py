"""Unit and anti-leakage verification tests for Stage E3 6-language benchmark generator.

Strictly writes ONLY to pytest `tmp_path` — NEVER touches `data/frozen/`.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

import mneme_d1.experiments.attribution.build_e2_suite as e2_mod
import mneme_d1.experiments.attribution_multilingual.build_e2b_suite as e2b_mod
from mneme_d1.experiments.benchmark.build_e3_suite import (
    CALIB_E3_SEED,
    DEV_E3_SEED,
    DEV_FAMILY_COUNTS_PER_LANG,
    E3_ALL_DOMAINS,
    E3_CALIB_DOMAINS,
    E3_DEV_DOMAINS,
    E3_LANGS,
    E3_POOLS,
    E3_TEST_DOMAINS,
    FORBIDDEN_PREVIOUS_DOMAINS,
    INERT_STOP_ROOTS,
    TEST_E3_SEED,
    TEST_FAMILY_COUNTS_PER_LANG,
    build_all_e3_splits,
    build_substituted_state,
    sha256_file,
    write_e3_suite,
)
from mneme_d1.measure.fragments import fragment_state


@pytest.fixture(scope="module")
def e3_splits() -> dict[str, list[dict[str, Any]]]:
    return build_all_e3_splits()


def _collect_strings(obj: Any) -> set[str]:
    out: set[str] = set()
    if isinstance(obj, str):
        out.add(obj)
    elif isinstance(obj, (list, tuple, set)):
        for item in obj:
            out.update(_collect_strings(item))
    elif isinstance(obj, dict):
        for val in obj.values():
            out.update(_collect_strings(val))
    return out


def _match_frags(frags: list[Any], matcher: dict[str, Any]) -> list[Any]:
    kind = matcher["kind"]
    target = matcher["target"]
    if kind == "json_path":
        return [f for f in frags if f.key == target]
    if kind == "text_substring":
        return [f for f in frags if target in f.raw_text]
    raise AssertionError(f"Unknown matcher kind: {kind}")


def test_e3_write_suite_counts_and_determinism(tmp_path: Path) -> None:
    d1 = tmp_path / "run1"
    d2 = tmp_path / "run2"
    d3 = tmp_path / "run3_alt_seed"

    res1 = write_e3_suite(d1)
    res2 = write_e3_suite(d2)
    res3 = write_e3_suite(d3, dev_seed=DEV_E3_SEED + 77)

    expected_counts = {
        "calib.jsonl": 240,
        "dev.jsonl": 360,
        "test.jsonl": 600,
        "tabular_dev.jsonl": 60,
        "tabular_test.jsonl": 100,
    }
    assert res1["sha256"] == res2["sha256"]
    assert (d1 / "manifest.sha256").read_bytes() == (d2 / "manifest.sha256").read_bytes()
    assert res1["sha256"]["dev.jsonl"] != res3["sha256"]["dev.jsonl"]
    assert res1["sha256"]["calib.jsonl"] == res3["sha256"]["calib.jsonl"]

    manifest_lines = (d1 / "manifest.sha256").read_text(encoding="utf-8").strip().splitlines()
    assert len(manifest_lines) == 5
    for line in manifest_lines:
        digest, fname = line.split("  ")
        fpath = d1 / fname
        assert fpath.exists()
        assert digest == sha256_file(fpath)
        assert fpath.read_bytes() == (d2 / fname).read_bytes()
        rows = [json.loads(x) for x in fpath.read_text(encoding="utf-8").splitlines() if x.strip()]
        assert len(rows) == expected_counts[fname]


def test_e3_exact_language_family_format_and_empty_counts(
    e3_splits: dict[str, list[dict[str, Any]]],
) -> None:
    # 1. Calib: 240 = 40 x 6 langs, exact 8 sterile inert each = 1,920 inert
    calib = e3_splits["calib.jsonl"]
    assert len(calib) == 240
    assert Counter(r["lang"] for r in calib) == {lg: 40 for lg in E3_LANGS}
    assert Counter(r["format"] for r in calib) == {"json": 96, "text": 84, "mixed": 60}
    assert {r["domain"] for r in calib} == set(E3_CALIB_DOMAINS)
    assert sum(len(r["inert_matchers"]) for r in calib) == 1920
    assert all(len(r["inert_matchers"]) == 8 and len(r["planted_specs"]) == 0 for r in calib)
    calib_states = {json.dumps(r["state"], ensure_ascii=False) for r in calib}
    assert len(calib_states) == 240

    # 2. Dev (360) and Test (600)
    specs = [
        ("dev.jsonl", 360, 60, E3_DEV_DOMAINS, DEV_FAMILY_COUNTS_PER_LANG, 540, 9),
        ("test.jsonl", 600, 100, E3_TEST_DOMAINS, TEST_FAMILY_COUNTS_PER_LANG, 900, 15),
    ]
    for fname, total_n, per_lang_n, doms, fam_counts, s123_inert_expected, s6_half in specs:
        rows = e3_splits[fname]
        assert len(rows) == total_n
        assert Counter(r["lang"] for r in rows) == {lg: per_lang_n for lg in E3_LANGS}
        assert {r["domain"] for r in rows} == set(doms)

        # Unique serialized states
        unique_states = {json.dumps(r["state"], ensure_ascii=False) for r in rows}
        assert len(unique_states) == total_n, f"{fname}: duplicate states found"

        # Exact family counts per language
        for lg in E3_LANGS:
            lg_fams = Counter(r["trap_family"] for r in rows if r["lang"] == lg)
            assert dict(lg_fams) == fam_counts, f"{fname}/{lg}: {lg_fams} != {fam_counts}"

        # All 3 formats present in EVERY family
        for fam in fam_counts:
            fam_fmts = {r["format"] for r in rows if r["trap_family"] == fam}
            assert fam_fmts == {"json", "text", "mixed"}, f"{fname}/{fam}: missing format {fam_fmts}"

        # S1+S2+S3 exact 6 sterile inert per case -> 540 dev / 900 test
        s123 = [r for r in rows if r["trap_family"] in ("S1_SINGLE", "S2_CONFLICT", "S3_JUNK")]
        assert all(len(r["inert_matchers"]) == 6 for r in s123)
        assert sum(len(r["inert_matchers"]) for r in s123) == s123_inert_expected

        # S6_EMPTY exact 50/50 split
        s6 = [r for r in rows if r["trap_family"] == "S6_EMPTY"]
        assert sum(1 for r in s6 if r["expected_empty_flag"] is True) == s6_half
        assert sum(1 for r in s6 if r["expected_empty_flag"] is False) == s6_half

        # Planted factor arity checks
        for r in rows:
            fam = r["trap_family"]
            n_p = len(r["planted_specs"])
            if fam == "M2_ADD":
                assert n_p == 2
            elif fam == "M3_ADD":
                assert n_p in (3, 4)
            elif fam in ("M_OR", "M_AND"):
                assert n_p == 2
            elif fam == "S7_LONG":
                assert n_p in (2, 3)
            elif fam in ("S1_SINGLE", "S2_CONFLICT", "S3_JUNK"):
                assert n_p == 1
            elif fam == "S6_EMPTY":
                assert n_p == (0 if r["expected_empty_flag"] else 2)


def test_e3_system_one_wire_contract(e3_splits: dict[str, list[dict[str, Any]]]) -> None:
    opts_by_domain: dict[str, set[str]] = {}
    for fname, rows in e3_splits.items():
        for r in rows:
            assert "instructions" not in r, f"{fname}/{r['case_id']}: forbidden top-level instructions"
            qid = r["primary_qid"]
            assert qid in r["questions"]
            q = r["questions"][qid]
            assert q["type"] == "choice"
            assert isinstance(q["instructions"], str) and len(q["instructions"].strip()) >= 10
            crit = q["criteria"]
            assert isinstance(crit, dict) and len(crit) == 4
            assert all(isinstance(k, str) and k and isinstance(v, str) and v for k, v in crit.items())
            opts_by_domain.setdefault(r["domain"], set()).update(crit.keys())

    assert set(opts_by_domain.keys()) == set(E3_ALL_DOMAINS)
    all_opts = [opt for opts in opts_by_domain.values() for opt in opts]
    assert len(all_opts) == 32 and len(set(all_opts)) == 32, "Option keys must be 100% unique across all 8 domains"


def test_e3_strict_anti_leakage_across_splits_and_previous_stages(
    e3_splits: dict[str, list[dict[str, Any]]],
) -> None:
    # 1. Domain disjointness
    assert set(E3_CALIB_DOMAINS).isdisjoint(E3_DEV_DOMAINS)
    assert set(E3_CALIB_DOMAINS).isdisjoint(E3_TEST_DOMAINS)
    assert set(E3_DEV_DOMAINS).isdisjoint(E3_TEST_DOMAINS)
    assert set(E3_ALL_DOMAINS).isdisjoint(FORBIDDEN_PREVIOUS_DOMAINS)

    # 2. Option keys disjoint from E2 and E2b
    e3_opts: set[str] = set()
    for fname in ("calib.jsonl", "dev.jsonl", "test.jsonl"):
        for r in e3_splits[fname]:
            e3_opts.update(r["questions"][r["primary_qid"]]["criteria"].keys())

    prev_opts: set[str] = set()
    repo_root = Path(__file__).resolve().parents[1]
    for raw_glob in ("data/raw/e2_dev/*.jsonl", "data/raw/e2b_dev/*.jsonl"):
        for fp in repo_root.glob(raw_glob):
            for line in fp.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                for q in rec.get("questions", {}).values():
                    if isinstance(q.get("criteria"), dict):
                        prev_opts.update(q["criteria"].keys())
    assert e3_opts.isdisjoint(prev_opts), f"Option key leak with E2/E2b: {e3_opts & prev_opts}"

    # 3. Entity pool disjointness across calib / dev / test AND vs E2 / E2b (exact AND substring >= 4)
    prev_ents: set[str] = set()
    for mod in (e2_mod, e2b_mod):
        for attr in dir(mod):
            if any(tok in attr.upper() for tok in ("POOL", "ENTITY", "NAME", "CIT", "TEAM", "ORG", "SERVICE")):
                prev_ents.update(_collect_strings(getattr(mod, attr)))

    e3_ent_sets = {sk: _collect_strings(E3_POOLS[sk]) for sk in ("calib", "dev", "test")}
    for a, b in (("calib", "dev"), ("calib", "test"), ("dev", "test")):
        assert e3_ent_sets[a].isdisjoint(e3_ent_sets[b]), f"Exact entity leak {a} vs {b}"
        sub = [
            (x, y)
            for x in e3_ent_sets[a]
            for y in e3_ent_sets[b]
            if len(x) >= 4 and len(y) >= 4 and (x.lower() in y.lower() or y.lower() in x.lower())
        ]
        assert not sub, f"Substring entity leak {a} vs {b}: {sub[:5]}"

    for sk, ents in e3_ent_sets.items():
        assert ents.isdisjoint(prev_ents), f"Exact entity leak E3[{sk}] vs E2/E2b: {ents & prev_ents}"
        sub = [
            (x, y)
            for x in ents
            for y in prev_ents
            if len(x) >= 4 and len(y) >= 4 and (x.lower() in y.lower() or y.lower() in x.lower())
        ]
        assert not sub, f"Substring entity leak E3[{sk}] vs E2/E2b: {sub[:5]}"

    # 4. Disjoint inert targets/keys and unique case_ids across splits
    all_cids: set[str] = set()
    inert_sets: dict[str, set[str]] = {}
    for fname in ("calib.jsonl", "dev.jsonl", "test.jsonl"):
        inerts: set[str] = set()
        for r in e3_splits[fname]:
            assert r["case_id"] not in all_cids
            all_cids.add(r["case_id"])
            for im in r["inert_matchers"]:
                inerts.add(im["target"])
        inert_sets[fname] = inerts
    assert inert_sets["calib.jsonl"].isdisjoint(inert_sets["dev.jsonl"])
    assert inert_sets["calib.jsonl"].isdisjoint(inert_sets["test.jsonl"])
    assert inert_sets["dev.jsonl"].isdisjoint(inert_sets["test.jsonl"])


def test_e3_language_independence(e3_splits: dict[str, list[dict[str, Any]]]) -> None:
    """Reviewer edit #3: 6 languages must be independently sampled, NOT translations of identical cases."""
    for fname in ("dev.jsonl", "test.jsonl"):
        rows = e3_splits[fname]
        # Domain-format sequence per language must NOT be identical across languages
        seqs = {
            lg: tuple((r["domain"], r["format"], len(r["planted_specs"])) for r in rows if r["lang"] == lg)
            for lg in E3_LANGS
        }
        assert len(set(seqs.values())) == len(E3_LANGS), f"{fname}: languages appear lockstep-translated!"


def test_e3_fragmentation_and_noncircular_substitution_all_1200_cases(
    e3_splits: dict[str, list[dict[str, Any]]],
) -> None:
    """Verify live `fragment_state()` alignment, Nebelgrau stop-list, and solo+joint value substitution on ALL 1,200 cases."""
    for fname in ("calib.jsonl", "dev.jsonl", "test.jsonl"):
        for case in e3_splits[fname]:
            cid = case["case_id"]
            lang = case["lang"]
            frags = fragment_state(case["state"], lang=lang)

            if case["trap_family"] == "S7_LONG":
                assert 28 <= len(frags) <= 36, f"{cid}: S7_LONG frags={len(frags)}"
                n_groups = len({f.group_id for f in frags})
                assert 6 <= n_groups <= 8, f"{cid}: S7_LONG groups={n_groups}"
            else:
                assert len(frags) <= 16, f"{cid}: non-S7 frags={len(frags)} > 16"

            planted_frag_ids: set[str] = set()
            planted_groups: list[str | None] = []
            for sp in case["planted_specs"]:
                for req_key in (
                    "slot_id",
                    "id_hint",
                    "matcher",
                    "planted_substring",
                    "neutral_substring",
                    "planted_value",
                    "neutral_value",
                    "expected_direction",
                ):
                    assert req_key in sp, f"{cid}: missing {req_key} in planted_spec"
                hits = _match_frags(frags, sp["matcher"])
                assert len(hits) == 1, f"{cid}: planted matcher matched {len(hits)} frags"
                planted_frag_ids.add(hits[0].id)
                planted_groups.append(hits[0].group_id)

            if case["trap_family"] == "S7_LONG":
                assert len(set(planted_groups)) == len(planted_groups), f"{cid}: planted share group {planted_groups}"

            inert_frag_ids: set[str] = set()
            inert_raw_by_id: dict[str, str] = {}
            for im in case["inert_matchers"]:
                assert "inert_template_id" in im and im["inert_template_id"]
                hits = _match_frags(frags, im)
                assert len(hits) == 1, f"{cid}: inert matcher matched {len(hits)} frags"
                inert_frag_ids.add(hits[0].id)
                inert_raw_by_id[hits[0].id] = hits[0].raw_text
                # Nebelgrau stop-list on BOTH target and full rendered fragment text
                low = (im["target"] + " " + hits[0].raw_text).lower()
                for root in INERT_STOP_ROOTS:
                    assert root not in low, f"{cid}: stop-root {root!r} in inert {hits[0].raw_text!r}"

            assert planted_frag_ids.isdisjoint(inert_frag_ids), f"{cid}: planted/inert fragment overlap"

            # Solo + joint value substitution checks
            n_specs = len(case["planted_specs"])
            if n_specs > 0:
                subsets = [[k] for k in range(n_specs)] + [list(range(n_specs))]
                for idxs in subsets:
                    sub = build_substituted_state(case, idxs)
                    assert type(sub) is type(case["state"])
                    assert sub != case["state"]
                    if isinstance(case["state"], dict):
                        raw_json = build_substituted_state(case, idxs, return_json_str=True)
                        assert isinstance(raw_json, str)
                        reparsed = json.loads(raw_json)
                        assert reparsed == sub
                        assert list(sub.keys()) == list(case["state"].keys()), f"{cid}: JSON key order changed"

                    sub_frags = fragment_state(sub, lang=lang)
                    assert len(sub_frags) == len(frags), f"{cid}/{idxs}: frag count changed"
                    changed = [i for i, (a, b) in enumerate(zip(frags, sub_frags)) if a.raw_text != b.raw_text]
                    assert len(changed) == len(idxs), f"{cid}/{idxs}: expected {len(idxs)} changed, got {len(changed)}"

                    # Inert fragments must stay byte-identical
                    sub_by_id = {f.id: f.raw_text for f in sub_frags}
                    for iid, orig_raw in inert_raw_by_id.items():
                        assert sub_by_id.get(iid) == orig_raw, f"{cid}/{idxs}: inert fragment {iid} mutated"


def test_e3_tabular_splits_schema_and_4class_balance(
    e3_splits: dict[str, list[dict[str, Any]]],
) -> None:
    checks = [
        ("tabular_dev.jsonl", 60, set(E3_DEV_DOMAINS)),
        ("tabular_test.jsonl", 100, set(E3_TEST_DOMAINS)),
    ]
    for fname, exp_n, exp_doms in checks:
        rows = e3_splits[fname]
        assert len(rows) == exp_n
        assert {r["domain"] for r in rows} == exp_doms

        by_dom_labels: dict[str, Counter[str]] = {}
        by_dom_top1: dict[str, set[str]] = {}
        for r in rows:
            assert isinstance(r["features"], dict) and len(r["features"]) >= 6
            assert all(isinstance(v, (int, float)) for v in r["features"].values())
            assert r["target_label"] in r["questions"][r["primary_qid"]]["criteria"]
            assert len(r["ground_truth_top_features"]) == 3
            assert len(r["noise_features"]) == 2
            for nf in r["noise_features"]:
                assert r["ground_truth_feature_weights"][nf] == 0.0
                assert nf not in r["ground_truth_top_features"]
            by_dom_labels.setdefault(r["domain"], Counter())[r["target_label"]] += 1
            by_dom_top1.setdefault(r["domain"], set()).add(r["ground_truth_top_features"][0])

        for dom in exp_doms:
            assert len(by_dom_labels[dom]) == 4, f"{fname}/{dom} missing classes: {by_dom_labels[dom]}"
            assert min(by_dom_labels[dom].values()) >= 3, f"{fname}/{dom} imbalanced: {by_dom_labels[dom]}"
            assert len(by_dom_top1[dom]) >= 3, f"{fname}/{dom} collinear top-1 drivers: {by_dom_top1[dom]}"


def test_e3_cli_invocation_writes_only_to_out_dir(tmp_path: Path) -> None:
    out_dir = tmp_path / "cli_out"
    proc = subprocess.run(
        [sys.executable, "-m", "mneme_d1.experiments.benchmark.build_e3_suite", "--out-dir", str(out_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stderr.strip() == "", f"Unexpected stderr warnings: {proc.stderr}"
    payload = json.loads(proc.stdout)
    assert payload["summary"]["calib"] == 240
    assert payload["summary"]["dev"] == 360
    assert payload["summary"]["test"] == 600
    assert payload["summary"]["tabular_dev"] == 60
    assert payload["summary"]["tabular_test"] == 100
    for fn in ("calib.jsonl", "dev.jsonl", "test.jsonl", "tabular_dev.jsonl", "tabular_test.jsonl", "manifest.sha256"):
        assert (out_dir / fn).exists()
