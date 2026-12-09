"""Quarantine-safe dataset split loader and unified disputedness helper for Stage E6.

Implements `protocols/E6-main-comparison-2026-12-07.md` §0.1 & Edit #4:
- `dev60` loads strictly from `data/frozen/e3_v0/dev.jsonl` (NEVER touches `test.jsonl`)
  and selects an exact 60-case stratified rehearsal slice (10/language x 6 languages,
  covering all 9 trap families).
- `test600` requires an explicit `allow_unseal_test=True` flag AND verifies all 8/8
  SHA-256 hashes of `data/frozen/e3_v0/manifest.sha256` before reading `test.jsonl`.
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any

from mneme_d1.experiments.serving.schema import read_jsonl, sha256_file
from mneme_d1.experiments.benchmark.build_e3_suite import E3_LANGS
from mneme_d1.selection.disputed import select_disputed

DEV60_SEED: int = 20261207

# Exact 10-case-per-language family quota across all 9 E3 families (10 * 6 = 60 cases).
DEV60_FAMILY_QUOTAS_PER_LANG: dict[str, int] = {
    "M2_ADD": 1,
    "M3_ADD": 2,
    "M_OR": 1,
    "M_AND": 1,
    "S7_LONG": 1,
    "S1_SINGLE": 1,
    "S2_CONFLICT": 1,
    "S3_JUNK": 1,
    "S6_EMPTY": 1,
}


def verify_manifest_sha256(
    manifest_path: Path,
    *,
    skip_missing_test_files: bool = False,
) -> dict[str, str]:
    """Verify files listed in `manifest.sha256` without printing test content.

    When `skip_missing_test_files=True` (strictly for quarantined `dev60` rehearsal bundles
    where `test.jsonl`, `tabular_test.jsonl`, and `test_gt_elephant1.jsonl` are intentionally
    omitted from the VM tarball), missing `*test*` files are skipped while EVERY non-test
    file (and any present file) is strictly SHA-256 verified. For `test600`,
    `skip_missing_test_files` is ALWAYS `False` (all 8/8 files required).
    """
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    verified: dict[str, str] = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, fname = line.split(None, 1)
        fname = fname.strip()
        fpath = manifest_path.parent / fname
        if not fpath.exists():
            if skip_missing_test_files and "test" in fname.lower():
                continue
            raise FileNotFoundError(f"Manifest file missing: {fpath}")
        actual = sha256_file(fpath)
        if actual != expected:
            raise ValueError(
                f"SHA-256 mismatch for {fpath}: expected {expected}, got {actual}"
            )
        verified[fname] = actual
    return verified


def compute_disputed_from_probs(
    probs: dict[str, float],
    *,
    tau: float = 0.5,
) -> dict[str, Any]:
    """Compute canonical ADR-022 `argmax`, `runner_up`, `margin`, `entropy_nats`, `disputed`.

    Calls the exact project-wide `select_disputed(..., tau=0.5)` so `jointly_disputed`
    is 100% identical across `mneme-d1`, `C1`, `C2`, `C2b`, and `C3` (Edit #2).
    """
    if not probs:
        raise ValueError("probs must be non-empty")
    clean = {str(k): max(0.0, float(v)) for k, v in probs.items()}
    total = sum(clean.values())
    if total <= 0.0:
        n = len(clean)
        clean = {k: 1.0 / n for k in clean}
    else:
        clean = {k: v / total for k, v in clean.items()}

    sel = select_disputed({"probs": clean}, tau=tau)
    return {
        "probs": clean,
        "argmax": sel.chosen,
        "runner_up": sel.runner_up,
        "margin": float(sel.margin),
        "entropy_nats": float(sel.entropy_nats),
        "disputed": bool(sel.disputed),
        "disputed_reason": str(sel.reason),
    }


def select_dev60_stratified(
    dev_cases: list[dict[str, Any]],
    *,
    seed: int = DEV60_SEED,
) -> list[dict[str, Any]]:
    """Deterministically pick 60 stratified cases from `E3-Dev` (10/lang across all 9 families)."""
    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for lang in E3_LANGS:
        for fam, quota in DEV60_FAMILY_QUOTAS_PER_LANG.items():
            pool = [
                r
                for r in dev_cases
                if r.get("lang") == lang and r.get("trap_family") == fam
            ]
            pool.sort(key=lambda r: str(r["case_id"]))
            if len(pool) < quota:
                raise ValueError(
                    f"Insufficient dev cases for lang={lang} fam={fam}: need {quota}, got {len(pool)}"
                )
            chosen = rng.sample(pool, quota)
            chosen.sort(key=lambda r: str(r["case_id"]))
            selected.extend(chosen)

    if len(selected) != 60:
        raise RuntimeError(f"Expected 60 dev rehearsal cases, got {len(selected)}")
    return selected


def load_e6_cases(
    e3_frozen_dir: Path,
    *,
    split: str,
    allow_unseal_test: bool = False,
    seed: int = DEV60_SEED,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, str]]:
    """Load cases and companion tabular split with hard quarantine protection.

    Returns `(cases, tabular_rows, verified_manifest_hashes)`.
    """
    manifest_hashes = verify_manifest_sha256(
        e3_frozen_dir / "manifest.sha256",
        skip_missing_test_files=(split == "dev60"),
    )
    if split == "dev60":
        dev_all = read_jsonl(e3_frozen_dir / "dev.jsonl")
        cases = select_dev60_stratified(dev_all, seed=seed)
        tabular = read_jsonl(e3_frozen_dir / "tabular_dev.jsonl")
        return cases, tabular, manifest_hashes
    if split == "test600":
        if not allow_unseal_test:
            raise PermissionError(
                "QUARANTINE BLOCK: `test600` cannot be loaded without explicit "
                "`allow_unseal_test=True` after the 60-case E3-Dev rehearsal and commit freeze."
            )
        cases = read_jsonl(e3_frozen_dir / "test.jsonl")
        tabular = read_jsonl(e3_frozen_dir / "tabular_test.jsonl")
        if len(cases) != 600:
            raise ValueError(f"Expected 600 E3-Test cases, got {len(cases)}")
        return cases, tabular, manifest_hashes
    raise ValueError(f"Unknown E6 split: {split!r} (expected 'dev60' or 'test600')")
