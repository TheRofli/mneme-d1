"""Build the blind GPU input file for pilot P8 (CPU, 0 CU).

Selects the cases that are disputed for elephant-1 (ADR-022) according to the stored cards of
earlier runs and writes ONLY what the GPU runner may see: `case_id, split, lang, state, questions,
primary_qid, stored_base_probs, effective_debias`. No planted specs, matchers, trap family or
ground truth leave the local machine.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from mneme_d1.experiments.serving.schema import read_jsonl, sha256_file, write_jsonl

DEV_STORED_DEFAULT = "runs/2026-12-05_E3_benchmark_a100_r2/raw/dev_e3.jsonl"
TEST_STORED_DEFAULT = "runs/2026-12-08_E6_test600_final_v3/raw/mneme_e6.jsonl"


def verify_manifest(frozen_dir: Path, names: list[str]) -> dict[str, str]:
    expected: dict[str, str] = {}
    for line in (frozen_dir / "manifest.sha256").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        digest, name = line.split(None, 1)
        expected[name.strip().lstrip("*")] = digest.lower()
    out: dict[str, str] = {}
    for name in names:
        actual = sha256_file(frozen_dir / name).lower()
        if expected.get(name) != actual:
            raise ValueError(f"manifest mismatch for {name}: {actual} != {expected.get(name)}")
        out[name] = actual
    return out


def build_inputs(
    frozen_dir: Path,
    dev_stored: Path,
    test_stored: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    hashes = verify_manifest(frozen_dir, ["dev.jsonl", "test.jsonl"])
    rows: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for split, data_name, stored_path in (
        ("dev", "dev.jsonl", dev_stored),
        ("test", "test.jsonl", test_stored),
    ):
        cases = {str(c["case_id"]): c for c in read_jsonl(frozen_dir / data_name)}
        stored = {str(r["case_id"]): r for r in read_jsonl(stored_path)}
        if set(cases) != set(stored):
            raise ValueError(f"{split}: stored rows do not cover the frozen cases")
        n = 0
        for cid in sorted(cases):
            card = stored[cid]["card"]
            if not bool(card["disputed"]):
                continue
            case = cases[cid]
            rows.append(
                {
                    "case_id": cid,
                    "split": split,
                    "lang": case["lang"],
                    "state": case["state"],
                    "questions": case["questions"],
                    "primary_qid": case["primary_qid"],
                    "stored_base_probs": dict(card["options"]),
                    "stored_chosen": str(card["chosen"]),
                }
            )
            n += 1
        counts[split] = n
    meta = {
        "frozen_hashes": hashes,
        "stored_sources": {
            "dev": {"path": str(dev_stored).replace("\\", "/"), "sha256": sha256_file(dev_stored)},
            "test": {"path": str(test_stored).replace("\\", "/"), "sha256": sha256_file(test_stored)},
        },
        "n_disputed": counts,
        "n_total": len(rows),
    }
    return rows, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen-dir", default="data/frozen/e3_v0")
    ap.add_argument("--dev-stored", default=DEV_STORED_DEFAULT)
    ap.add_argument("--test-stored", default=TEST_STORED_DEFAULT)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows, meta = build_inputs(Path(args.frozen_dir), Path(args.dev_stored), Path(args.test_stored))
    out = Path(args.out)
    write_jsonl(out, rows)
    meta["inputs_sha256"] = sha256_file(out)
    out.with_suffix(".meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
