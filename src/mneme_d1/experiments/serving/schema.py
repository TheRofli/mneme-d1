"""Canonical System One request/response schema and normalization helpers for Stage E1.

Normalizes outputs from OneJev (`qev`), OmniJev `Flide`, and `vLLM` `/v1/systemone`
into a uniform probability representation so `score_e1.py` compares all engines
identically across `noul`, `choice`, and `score` questions.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any


def sha256_file(path: str | Path) -> str:
    """Compute hex SHA-256 of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(obj: Any) -> str:
    """Deterministic UTF-8 JSON encoding."""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def normalize_distribution(probs: dict[str, float]) -> dict[str, float]:
    """Normalize a non-negative probability map so values sum to 1.0."""
    cleaned: dict[str, float] = {}
    for k, v in probs.items():
        fv = float(v)
        if math.isnan(fv) or math.isinf(fv) or fv < 0.0:
            raise ValueError(f"Invalid probability {v!r} for option {k!r}")
        cleaned[str(k)] = fv
    total = sum(cleaned.values())
    if total <= 0.0:
        raise ValueError(f"Zero total probability mass: {probs!r}")
    return {k: v / total for k, v in cleaned.items()}


def normalize_answer(
    q_spec: dict[str, Any],
    raw_ans: dict[str, Any],
    diagnostics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert any engine's `/v1/systemone` answer object into canonical E1 format.

    Canonical format:
        {
          "type": "noul" | "choice" | "score",
          "probs": {option_or_level_str: float},   # sums to 1.0
          "argmax": str,
          "margin": float,                         # p(top1) - p(top2)
          "expected_score": float | None,          # only for score
          "label_mass": float | None,
          "raw_confidence": float | None,
        }
    """
    qtype = q_spec["type"]
    label_mass = None
    if diagnostics and isinstance(diagnostics, dict) and "label_mass" in diagnostics:
        label_mass = float(diagnostics["label_mass"])
    elif "label_mass" in raw_ans and raw_ans["label_mass"] is not None:
        label_mass = float(raw_ans["label_mass"])

    raw_conf = raw_ans.get("confidence")
    raw_conf = float(raw_conf) if raw_conf is not None else None

    if qtype == "noul":
        if "noul" in raw_ans and raw_ans["noul"] is not None:
            p_yes = float(raw_ans["noul"])
            probs = normalize_distribution({"yes": p_yes, "no": max(0.0, 1.0 - p_yes)})
        elif "probabilities" in raw_ans and isinstance(raw_ans["probabilities"], dict):
            rp = raw_ans["probabilities"]
            p_yes = rp.get("yes", rp.get("true", rp.get("True")))
            p_no = rp.get("no", rp.get("false", rp.get("False")))
            if p_yes is None or p_no is None:
                raise ValueError(f"Cannot parse noul probabilities: {rp!r}")
            probs = normalize_distribution({"yes": float(p_yes), "no": float(p_no)})
        else:
            raise ValueError(f"Missing noul value in answer: {raw_ans!r}")
        expected_score = None

    elif qtype == "choice":
        rp = raw_ans.get("probabilities")
        if not isinstance(rp, dict) or not rp:
            raise ValueError(f"Missing choice probabilities in answer: {raw_ans!r}")
        expected_keys = list(q_spec["criteria"].keys()) if isinstance(q_spec.get("criteria"), dict) else None
        if expected_keys is not None:
            missing = [k for k in expected_keys if k not in rp]
            if missing:
                raise ValueError(f"Choice answer missing options {missing}: got {list(rp.keys())}")
            probs = normalize_distribution({k: float(rp[k]) for k in expected_keys})
        else:
            probs = normalize_distribution({str(k): float(v) for k, v in rp.items()})
        expected_score = None

    elif qtype == "score":
        rp = raw_ans.get("probabilities")
        criteria = q_spec.get("criteria", [])
        n_levels = len(criteria)
        if isinstance(rp, list):
            if n_levels and len(rp) != n_levels:
                raise ValueError(f"Score list length {len(rp)} != {n_levels}")
            probs = normalize_distribution({str(i): float(v) for i, v in enumerate(rp)})
        elif isinstance(rp, dict) and rp:
            # Engines may key score probabilities by "0", "1", ... or by level name.
            if all(str(i) in rp for i in range(n_levels)) and n_levels > 0:
                probs = normalize_distribution({str(i): float(rp[str(i)]) for i in range(n_levels)})
            elif n_levels > 0 and all(str(lbl) in rp for lbl in criteria):
                probs = normalize_distribution({str(i): float(rp[str(lbl)]) for i, lbl in enumerate(criteria)})
            else:
                probs = normalize_distribution({str(k): float(v) for k, v in rp.items()})
        else:
            raise ValueError(f"Missing score probabilities in answer: {raw_ans!r}")
        expected_score = sum(int(k) * v for k, v in probs.items() if k.isdigit())

    else:
        raise ValueError(f"Unsupported question type: {qtype!r}")

    ordered = sorted(probs.items(), key=lambda kv: (-kv[1], kv[0]))
    top1_key, top1_p = ordered[0]
    top2_p = ordered[1][1] if len(ordered) > 1 else 0.0
    margin = top1_p - top2_p

    return {
        "type": qtype,
        "probs": probs,
        "argmax": top1_key,
        "margin": margin,
        "expected_score": expected_score,
        "label_mass": label_mass,
        "raw_confidence": raw_conf,
    }


def entropy_nats(probs: dict[str, float]) -> float:
    """Shannon entropy in nats of a normalized distribution."""
    return -sum(p * math.log(p) for p in probs.values() if p > 0.0)


def logit_clipped(p: float, eps: float = 1e-6) -> float:
    """Clipped log-odds log(p / (1 - p))."""
    pc = min(max(float(p), eps), 1.0 - eps)
    return math.log(pc / (1.0 - pc))


def kl_divergence(p_ref: dict[str, float], p_cand: dict[str, float], eps: float = 1e-7) -> float:
    """Smoothed KL(p_ref || p_cand) in nats with additive epsilon smoothing."""
    keys = sorted(set(p_ref.keys()) | set(p_cand.keys()))
    if set(p_ref.keys()) != set(p_cand.keys()):
        raise ValueError(f"Mismatched option keys: {sorted(p_ref)} vs {sorted(p_cand)}")
    ref_raw = {k: float(p_ref[k]) + eps for k in keys}
    cand_raw = {k: float(p_cand[k]) + eps for k in keys}
    s_ref = sum(ref_raw.values())
    s_cand = sum(cand_raw.values())
    return sum((ref_raw[k] / s_ref) * math.log((ref_raw[k] / s_ref) / (cand_raw[k] / s_cand)) for k in keys)


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    """Write a list of dicts to UTF-8 JSONL deterministically."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read UTF-8 JSONL into a list of dicts."""
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows
