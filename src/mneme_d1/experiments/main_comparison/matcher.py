"""Symmetric cross-lingual citation-to-fragment matcher for Stage E6.

Implements `protocols/E6-main-comparison-2026-12-07.md` §3 & Edit #3:
- `extract_mneme_tag_ids`: exact `[F#]` extraction from `mneme-d1` final output (`FOR`/`AGAINST`/`WHY`).
- `strip_mneme_tags`: strips `[F#]` tags cleanly from `mneme-d1` prose so ALL 600 `mneme-d1`
  explanations can pass through the EXACT SAME blind Stage B matcher as competitors
  (`mneme_blind_matched`).
- `run_stage_a_detector`: deterministic lexical/key/code recall-audit cross-check (`0` LLM).
  NEVER overrides Stage B automatically (prevents false penalties when CoT mentions and
  explicitly discards an irrelevant domain or metadata fragment).
- `build_stage_b_matcher_messages` / `parse_stage_b_matcher_output`: blind cross-lingual
  citation mapper (`openai/gpt-oss-120b`, Apache-2.0, `T=0.0`) returning strictly
  `{"cited_ids": [...], "dismissed_ids": [...]}` without seeing `planted`/`inert`/`gt_active`
  or system identity.
- `export_matcher_audit_pack`: exports stratified 60-card competitor audit (`audit_60_matcher.csv`
  & `.jsonl`, 20 C1 + 20 C2 + 20 C3, 10/lang across all 6 languages; supports disjoint
  second 60-card sample via `exclude_keys` per Edit #3) plus optional C2b and stripped mneme samples.
"""

from __future__ import annotations

import csv
import json
import random
import re
from pathlib import Path
from typing import Any, Iterable

from mneme_d1.experiments.benchmark.build_e3_suite import E3_LANGS
from mneme_d1.experiments.writer.colab_e4b2_synth import _extract_balanced_json_objects
from mneme_d1.measure.fragments import Fragment, fragment_state

_TAG_RE = re.compile(r"\[(F\d+)\]")
_TAG_LINE_STRIP_RE = re.compile(r"\s*\[F\d+\]\s*")
_CODE_RE = re.compile(
    r"(?<![A-Za-z0-9_-])("
    r"sha256-[0-9a-f]{6,}|"
    r"[A-Z]{1,4}\d?-[A-Z0-9]{2,}(?:-[A-Z0-9]{2,})*|"
    r"WRAP-\d+|TAB-\d+|UTF-8(?:-[A-Z]+)?|LF-[A-Z]+|SCHEMA-[A-Z0-9]+"
    r")(?![A-Za-z0-9_-])"
)
_WORD_RE = re.compile(r"[A-Za-z0-9_\u00C0-\u024F\u0400-\u04FF]+|[\u4e00-\u9fff]")
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_HARMONY_FINAL_RE = re.compile(
    r"<\|channel\|>final(?:\s*<\|constrain\|>[^<]*)?<\|message\|>(.*?)(?:<\|return\|>|<\|end\|>|$)",
    re.DOTALL,
)
_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)

# Generic synthetic keys that do not uniquely identify a single fragment in prose.
_GENERIC_KEYS: frozenset[str] = frozenset(
    {
        "narrative",
        "text",
        "body",
        "note",
        "notes",
        "case_ref",
        "subject",
        "organization",
        "product",
        "base_profile",
        "context_balance",
    }
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
        "has", "have", "had", "not", "but", "into", "over", "under", "than", "also",
        "its", "their", "been", "being", "will", "would", "should", "could", "all",
        "any", "per", "set", "equals", "uses", "reads", "measures", "fixed", "shows",
        "что", "для", "при", "или", "как", "это", "был", "была", "были", "без", "под",
        "над", "все", "его", "она", "они", "так", "уже", "чем", "после", "перед",
        "der", "die", "das", "und", "mit", "von", "für", "auf", "ist", "sind", "ein", "eine",
        "les", "des", "une", "pour", "dans", "par", "sur", "avec", "est", "sont", "que",
        "los", "las", "una", "por", "para", "con", "del", "que", "son", "está", "como",
    }
)

STAGE_B_MATCHER_PROMPT_VERSION: str = "e6_stage_b_blind_v3"

STAGE_B_SYSTEM_PROMPT: str = (
    "You are an impartial, precise cross-lingual citation aligner for decision explanations. "
    "Given a numbered list of input fragments [F1]..[Fm] and ONE explanation text, identify "
    "which input fragments the explanation cites as active factors/evidence (supporting OR opposing) "
    "and which fragments it explicitly mentions ONLY to dismiss as irrelevant, background, or non-decisive. "
    "Respond ONLY with a single compact JSON object."
)


def extract_mneme_tag_ids(v2_or_rendered_text: str) -> list[str]:
    """Extract unique cited fragment IDs `[F#]` from `mneme-d1` text in order of appearance.

    Reads only `FOR:`, `AGAINST:`, and `WHY ...:` sections (ignores `DECISION:` and `NOTE:`).
    """
    if not v2_or_rendered_text:
        return []
    cited: list[str] = []
    seen: set[str] = set()
    in_factor_section = False
    for raw_line in v2_or_rendered_text.splitlines():
        line = raw_line.strip()
        upper = line.upper()
        if upper.startswith("DECISION:") or upper.startswith("NOTE:"):
            in_factor_section = False
            continue
        if upper.startswith("FOR:") or upper.startswith("AGAINST:") or upper.startswith("WHY "):
            in_factor_section = True
            continue
        if not in_factor_section:
            continue
        for m in _TAG_RE.finditer(line):
            fid = m.group(1)
            if fid not in seen:
                seen.add(fid)
                cited.append(fid)
    return cited


def strip_mneme_tags(v2_text: str) -> str:
    """Remove `[F#]` bracket tags from `mneme-d1` format-v2 prose for symmetric blind matching.

    Preserves the full prose of `DECISION`, `FOR`, `AGAINST`, and `WHY` (dropping any `NOTE:`
    footer if passed a rendered explanation, and dropping trailing `Δp`/`Δlogit` metric tails)
    so the blind Stage B matcher sees purely natural text without any `[F#]` cheat tags.
    """
    if not v2_text:
        return ""
    out_lines: list[str] = []
    for raw_line in v2_text.splitlines():
        line = raw_line.rstrip()
        if line.strip().upper().startswith("NOTE:"):
            break
        # Strip bracketed `[F#]` tags cleanly while preserving bullet leading `- `
        cleaned = re.sub(r"^(\s*-\s*)\[F\d+\]\s*", r"\1", line)
        cleaned = _TAG_LINE_STRIP_RE.sub(" ", cleaned)
        # Strip rendered trailing numeric attribution suffix `(Δp=..., Δlogit=...)` if present
        cleaned = re.sub(r"\s*\((?:Δp|Δlogit|Δcontrast)[^)]*\)\s*$", "", cleaned)
        out_lines.append(cleaned.strip())
    return "\n".join(out_lines).strip()


def _content_tokens(text: str) -> set[str]:
    toks: set[str] = set()
    for m in _WORD_RE.finditer(text.lower()):
        t = m.group(0)
        if len(t) == 1 and ord(t) < 128:
            continue
        if t in _STOPWORDS:
            continue
        toks.add(t)
    return toks


def run_stage_a_detector(
    fragments: list[Fragment],
    explanation_text: str,
) -> dict[str, Any]:
    """Deterministic lexical/key/code recall-audit detector (`0` LLM).

    Returns matched IDs and match reasons per fragment. Used strictly for audit cross-checks
    (`A \\ (B_cited ∪ B_dismissed)`), NEVER blindly unioned into Stage B (Edit #3 / pre-flight fix).
    """
    if not explanation_text or not explanation_text.strip():
        return {"matched_ids": [], "reasons": {}}

    exp_low = explanation_text.lower()
    exp_codes = set(_CODE_RE.findall(explanation_text))
    exp_tokens = _content_tokens(explanation_text)

    matched_ids: list[str] = []
    reasons: dict[str, list[str]] = {}

    for frag in fragments:
        frag_reasons: list[str] = []

        # 1. Exact non-generic JSON key match (leaf key or dotted path)
        if frag.key:
            key_leaf = frag.key.rsplit(".", 1)[-1].strip()
            if (
                key_leaf
                and key_leaf.lower() not in _GENERIC_KEYS
                and not key_leaf.lower().startswith("sent_")
                and "[" not in key_leaf
            ):
                key_pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(key_leaf)}(?![A-Za-z0-9_])", re.IGNORECASE)
                if key_pat.search(explanation_text):
                    frag_reasons.append(f"exact_key:{key_leaf}")

        # 2. Unique structured code overlap (`sha256-...`, `TAB-02`, `WRAP-100`, `T3-NODE-...`, etc.)
        frag_codes = set(_CODE_RE.findall(frag.raw_text))
        shared_codes = sorted(frag_codes & exp_codes)
        if shared_codes:
            frag_reasons.append(f"exact_code:{','.join(shared_codes)}")

        # 3. High normalized content-token overlap (>= 60% on fragments with >= 4 content tokens)
        # Strip leading JSON key before colon so generic key words don't skew sentence overlap
        span_body = frag.raw_text.split(":", 1)[1] if (frag.kind == "json_leaf" and ":" in frag.raw_text) else frag.raw_text
        ftoks = _content_tokens(span_body)
        if len(ftoks) >= 4:
            overlap = len(ftoks & exp_tokens) / len(ftoks)
            if overlap >= 0.60:
                frag_reasons.append(f"token_overlap:{overlap:.2f}")
        elif len(span_body.strip()) >= 12 and span_body.strip().lower() in exp_low:
            frag_reasons.append("verbatim_span")

        if frag_reasons:
            matched_ids.append(frag.id)
            reasons[frag.id] = frag_reasons

    return {"matched_ids": matched_ids, "reasons": reasons}


def build_stage_b_matcher_messages(
    fragments: list[Fragment],
    explanation_text: str,
    *,
    input_lang: str = "en",
) -> list[dict[str, str]]:
    """Build blind cross-lingual Stage B citation-alignment prompt for `openai/gpt-oss-120b`.

    Strictly blinded: receives ONLY canonical `[F1]..[Fm]` fragments and the explanation text
    (zero `planted`/`inert`/`gt_active` metadata, zero system identity).
    """
    frag_lines = [f"[{f.id}] {f.raw_text}" for f in fragments]
    frag_block = "\n".join(frag_lines)

    user_prompt = (
        f"INPUT FRAGMENTS (input language: {input_lang}):\n"
        f"{frag_block}\n\n"
        f"EXPLANATION TEXT (may be in English or {input_lang}):\n"
        f"{explanation_text.strip()}\n\n"
        "TASK:\n"
        "Classify which fragments from [F1]..[Fm] the explanation text refers to:\n"
        '1. "cited_ids": fragments that the explanation explicitly cites, quotes, paraphrases, or translates '
        "as a factor/reason/evidence weighed in the decision — INCLUDING BOTH supporting factors AND opposing, "
        "mitigating, or outweighed/concessive factors (for example: 'Although X is valid...', 'While Y exists, it is overridden by Z...', "
        "or any technical/metadata field claimed to support or oppose the decision, even indirectly).\n"
        '2. "dismissed_ids": ONLY fragments (technical metadata OR domain facts) that the explanation mentions '
        "strictly to explicitly declare them COMPLETELY IRRELEVANT, unrelated noise, or NOT influencing the decision at all "
        "(for example: 'is irrelevant', 'metadata/UI fields can be ignored', 'does not affect the decision'). "
        "Do NOT put an outweighed/concessive counter-factor or a field argued to indirectly support the decision into dismissed_ids — those belong in cited_ids!\n\n"
        "STRICT RULES:\n"
        "- SYSTEMATIC SCAN REQUIRED: Carefully inspect EVERY fragment from [F1] through [Fm] (do not stop early on long inputs with 20-40 fragments).\n"
        "- Cross-lingual matching IS REQUIRED: if an input fragment is in Russian/Spanish/German/French/Chinese "
        "and the explanation translates or paraphrases that exact fact in English (or vice versa), MATCH IT!\n"
        "- Equivalent numerals and clear references: treat written-out vs digit numbers as identical "
        "('sixty' = '60', 'шестьдесят' = '60', 'achtundfünfzig' = '58'); if the explanation unmistakably cites a specific fragment's fact "
        "(even with a minor digit typo or rounding), STILL match that fragment.\n"
        "- PREAMBLE / INVENTORY & STANDALONE HEADER RULE: Some explanations begin with a raw inventory/summary "
        "(e.g., 'The evidence shows: ...' or a segregated list like 'Other technical details: ...') before reasoning. "
        "Do NOT put standalone ID/header/location/subject fragments (such as case_ref, codigo_caso, vorgangs_code, номер_дела, "
        "subject, organization, product, or routine clinic/branch header) OR a segregated 'Other technical details' block into cited_ids "
        "if they are merely echoed in a preamble/inventory and NOT used in the reasoning as a supporting or opposing factor! "
        "Also do NOT add a separate standalone header/ID fragment merely because that same ID or name appears inside a longer narrative fragment quoted by the explanation.\n"
        "- REPEATED TEMPLATE RULE: If the explanation quotes or paraphrases a sentence/template that appears verbatim across multiple fragments "
        "without specifying a unique code/ID that disambiguates one copy, consistently match ALL fragments containing that exact quoted sentence.\n"
        "- A fragment ID CANNOT appear in both cited_ids and dismissed_ids.\n"
        "- If the explanation says no factors drove the decision (or cites nothing from the list), return empty lists.\n"
        "- Use ONLY valid IDs from the list above.\n\n"
        'Respond ONLY with JSON: {"cited_ids": ["F1", ...], "dismissed_ids": ["F2", ...]}'
    )
    return [
        {"role": "system", "content": STAGE_B_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def parse_stage_b_matcher_output(
    raw_text: str,
    valid_ids: Iterable[str],
) -> dict[str, Any]:
    """Parse blind Stage B JSON output cleanly (handles Harmony channel / `<think>` / fences)."""
    valid_set = set(valid_ids)
    if not isinstance(raw_text, str) or not raw_text.strip():
        return {
            "cited_ids": [],
            "dismissed_ids": [],
            "parse_ok": False,
            "error": "empty_output",
        }

    harmony = _HARMONY_FINAL_RE.findall(raw_text)
    if harmony:
        cleaned = harmony[-1].strip()
    else:
        # vLLM default skip_special_tokens=True flattens `<|start|>assistant<|channel|>final<|message|>`
        # into literal `assistantfinal` — slice strictly after the last `assistantfinal` so stray
        # quotes/braces inside the analysis trace can never desync JSON extraction.
        af_idx = raw_text.rfind("assistantfinal")
        cleaned = raw_text[af_idx + len("assistantfinal") :].strip() if af_idx != -1 else raw_text.strip()
    cleaned = _THINK_RE.sub("", cleaned).strip()

    candidates: list[str] = [cleaned]
    for m in _FENCE_RE.finditer(cleaned):
        candidates.append(m.group(1).strip())
    balanced = _extract_balanced_json_objects(cleaned)
    candidates.extend(reversed(balanced))

    parsed: dict[str, Any] | None = None
    for cand in candidates:
        if not cand or not cand.startswith("{"):
            continue
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and ("cited_ids" in obj or "dismissed_ids" in obj):
            parsed = obj
            break

    if parsed is None:
        return {
            "cited_ids": [],
            "dismissed_ids": [],
            "parse_ok": False,
            "error": "json_parse_failed",
        }

    def _norm_ids(raw_list: Any) -> list[str]:
        if not isinstance(raw_list, list):
            return []
        out: list[str] = []
        seen: set[str] = set()
        for item in raw_list:
            s = str(item).strip().strip("[]").upper()
            if s in valid_set and s not in seen:
                seen.add(s)
                out.append(s)
        return out

    dismissed = _norm_ids(parsed.get("dismissed_ids", []))
    dismissed_set = set(dismissed)
    cited = [fid for fid in _norm_ids(parsed.get("cited_ids", [])) if fid not in dismissed_set]

    return {
        "cited_ids": cited,
        "dismissed_ids": dismissed,
        "parse_ok": True,
        "error": None,
    }


def export_matcher_audit_pack(
    *,
    cases_by_id: dict[str, dict[str, Any]],
    matched_records_by_sys: dict[str, dict[str, dict[str, Any]]],
    out_dir: Path,
    seed: int = 20261207,
    competitor_systems: tuple[str, ...] = ("C1_opendecider", "C2_jeff_qwen", "C3_unmeasured"),
    per_system_total: int = 20,
    exclude_keys: set[tuple[str, str]] | None = None,
    filename_prefix: str = "audit_60_matcher",
) -> dict[str, Any]:
    """Export stratified 60-card matcher audit (`audit_60_matcher.csv` & `.jsonl`) for Claude & auditor.

    Draws `per_system_total` explanations per primary competitor (default 20 x 3 = 60),
    balanced across all 6 languages (`10` per language total across the 3 systems),
    and records Stage B `cited_ids`, `dismissed_ids`, Stage A `matched_ids`,
    and `stage_a_only_diff` (`A \\ (B_cited ∪ B_dismissed)`).
    """
    rng = random.Random(seed)
    excl = exclude_keys or set()
    n_sys = len(competitor_systems)
    total_target = per_system_total * n_sys

    # Assign exact per-(system, lang) quotas summing to per_system_total per system & total_target/6 per lang
    # For 3 systems x 20 = 60 across 6 langs -> 10 per lang: e.g. cyclic [4,3,3], [3,4,3], [3,3,4], ...
    base_per_cell = per_system_total // len(E3_LANGS)
    rem = per_system_total % len(E3_LANGS)
    quotas: dict[tuple[str, str], int] = {}
    for s_idx, sys_name in enumerate(competitor_systems):
        for l_idx, lang in enumerate(E3_LANGS):
            extra = 1 if ((l_idx - s_idx) % len(E3_LANGS)) < rem else 0
            quotas[(sys_name, lang)] = base_per_cell + extra

    selected_rows: list[dict[str, Any]] = []
    for sys_name in competitor_systems:
        rec_map = matched_records_by_sys.get(sys_name, {})
        for lang in E3_LANGS:
            q = quotas[(sys_name, lang)]
            pool = [
                cid
                for cid, rec in rec_map.items()
                if cid in cases_by_id
                and cases_by_id[cid].get("lang") == lang
                and cases_by_id[cid].get("trap_family") != "S6_EMPTY"
                and (sys_name, cid) not in excl
                and str(rec.get("explanation_text", "")).strip()
            ]
            pool.sort()
            take = min(q, len(pool))
            chosen_cids = rng.sample(pool, take) if take > 0 else []
            chosen_cids.sort()
            for cid in chosen_cids:
                case = cases_by_id[cid]
                rec = rec_map[cid]
                frags = fragment_state(case["state"])
                cited = list(rec.get("stage_b_cited_ids", []))
                dismissed = list(rec.get("stage_b_dismissed_ids", []))
                stage_a = list(rec.get("stage_a_matched_ids", []))
                a_only = sorted(set(stage_a) - set(cited) - set(dismissed))
                frag_text = " || ".join(f"[{f.id}] {f.raw_text}" for f in frags)
                selected_rows.append(
                    {
                        "audit_id": f"AUD_{len(selected_rows) + 1:03d}",
                        "system": sys_name,
                        "case_id": cid,
                        "lang": lang,
                        "format": case.get("format"),
                        "trap_family": case.get("trap_family"),
                        "fragments_list": frag_text,
                        "explanation_text": str(rec.get("explanation_text", "")).strip(),
                        "stage_b_cited_ids": ",".join(cited),
                        "stage_b_dismissed_ids": ",".join(dismissed),
                        "stage_a_matched_ids": ",".join(stage_a),
                        "stage_a_only_diff": ",".join(a_only),
                        "human_true_cited_ids": "",
                        "audit_notes": "",
                    }
                )

    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"{filename_prefix}.jsonl"
    csv_path = out_dir / f"{filename_prefix}.csv"

    with jsonl_path.open("w", encoding="utf-8") as fh:
        for row in selected_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    fieldnames = [
        "audit_id",
        "system",
        "case_id",
        "lang",
        "format",
        "trap_family",
        "fragments_list",
        "explanation_text",
        "stage_b_cited_ids",
        "stage_b_dismissed_ids",
        "stage_a_matched_ids",
        "stage_a_only_diff",
        "human_true_cited_ids",
        "audit_notes",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(selected_rows)

    return {
        "n_rows": len(selected_rows),
        "target_rows": total_target,
        "jsonl_path": str(jsonl_path),
        "csv_path": str(csv_path),
        "selected_keys": [(r["system"], r["case_id"]) for r in selected_rows],
    }
