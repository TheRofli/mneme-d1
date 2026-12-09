"""Probe P7 execution runner: Reference (`flide serve`) + Single-Process `baselabs/elephant-1`.

Implements `protocols/P7-single-process-elephant-2026-12-05.md` §§2–4:
- Phase 1 (`--phase ref`): probes an external `flide serve --batch-invariant` endpoint on
  all 103 decision requests (83 from E1 `eval_83` + 20 multilingual `?debias=3` from E2b)
  and the E1 16-ablation @ ~2000-token batch speed benchmark (2 warmup + 5 timed).
- Phase 2 (`--phase single_process`): runs in a fresh Python process with ONE loaded copy
  of `baselabs/elephant-1` via `flide.runtime.engine.Engine(..., batch_invariant=True)`,
  serving `/v1/systemone` via in-process `uvicorn` thread while running causal generation
  and unmerged PEFT LoRA isolation (`r=16, alpha=32, seed=20261205, lora_B std=0.01`,
  NEVER calling `merge_adapter()`) on the exact same weight tensors.

CLI usage:
  python -m mneme_d1.experiments.pilot_single_process.runner_p7 --phase ref --base-url http://127.0.0.1:8001 ...
  python -m mneme_d1.experiments.pilot_single_process.runner_p7 --phase single_process --model-dir /content/models/elephant-1 ...
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import socket
import sys
import threading
import time
import traceback
import urllib.request
from pathlib import Path
from typing import Any

import httpx

from mneme_d1.experiments.serving.runner_client import query_nvidia_vram_gib
from mneme_d1.experiments.serving.schema import normalize_answer, read_jsonl

P7_SEED: int = 20261205
EXPECTED_P4_CARDS_SHA: str = "259739a2b867c534963c4666147fdfbed146ee7d43891314998c126d697d3408"
P7_E2B_LANGS: tuple[str, ...] = ("en", "ru", "es", "de", "fr", "zh")
P7_LORA_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
P7_LORA_R: int = 16
P7_LORA_ALPHA: int = 32
P7_LORA_B_STD: float = 0.01
P7_MAX_NEW_TOKENS: int = 256
P7_SPEED_WARMUP_RUNS: int = 2
P7_SPEED_TIMED_RUNS: int = 5


class _P7Logger:
    def __init__(self, log_path: Path) -> None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = log_path.open("a", encoding="utf-8", newline="\n")

    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] [runner_p7] {msg}"
        print(line, flush=True)
        self._fh.write(line + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


# ---------------------------------------------------------------------------
# Deterministic Dataset Builders (103 decisions, 16x2k speed batch, 20 P6 cards)
# ---------------------------------------------------------------------------

def build_p7_decision_suite(data_root: Path) -> list[dict[str, Any]]:
    """Build exact 103 decision cases: 83 from E1 `eval_83` + 20 multilingual `?debias=3` from E2b."""
    suite_rows = read_jsonl(data_root / "e1_probe_suite.jsonl")
    smoke_rows = read_jsonl(data_root / "e1_typed_decisions_smoke20.jsonl")
    e2b_rows = read_jsonl(data_root / "e2b_dev" / "eval_e2b.jsonl")

    s1 = [r for r in suite_rows if r["section"] == "S1"]
    s5_oracle = [r for r in suite_rows if r["section"] == "S5" and r.get("in_oracle_eval")]
    eval_83 = s1 + smoke_rows + s5_oracle
    if len(eval_83) != 83:
        raise ValueError(f"Expected 83 E1 eval cases, got {len(eval_83)}")

    out: list[dict[str, Any]] = []
    for row in eval_83:
        out.append(
            {
                "case_id": str(row["case_id"]),
                "source": "e1_eval_83",
                "section": str(row.get("section", "smoke20")),
                "lang": str(row.get("lang", "en")),
                "debias": 1,
                "single_q_per_req": True,
                "state": row["state"],
                "questions": row["questions"],
            }
        )

    # Select exactly 20 multilingual choice (>=3 options) cases covering all 6 languages round-robin:
    # 4 en, 4 ru, 3 es, 3 de, 3 fr, 3 zh = 20 cases.
    choice_by_lang: dict[str, list[dict[str, Any]]] = {lg: [] for lg in P7_E2B_LANGS}
    for row in e2b_rows:
        lg = str(row.get("lang", ""))
        if lg not in choice_by_lang:
            continue
        has_choice3 = any(
            q.get("type") == "choice" and isinstance(q.get("criteria"), dict) and len(q["criteria"]) >= 3
            for q in row["questions"].values()
        )
        if has_choice3:
            choice_by_lang[lg].append(row)

    picked_e2b: list[dict[str, Any]] = []
    idx_by_lang = {lg: 0 for lg in P7_E2B_LANGS}
    while len(picked_e2b) < 20:
        progressed = False
        for lg in P7_E2B_LANGS:
            if len(picked_e2b) >= 20:
                break
            i = idx_by_lang[lg]
            if i < len(choice_by_lang[lg]):
                picked_e2b.append(choice_by_lang[lg][i])
                idx_by_lang[lg] = i + 1
                progressed = True
        if not progressed:
            break

    if len(picked_e2b) != 20:
        raise ValueError(f"Expected 20 multilingual E2b choice cases, got {len(picked_e2b)}")

    for row in picked_e2b:
        out.append(
            {
                "case_id": str(row["case_id"]),
                "source": "e2b_multilang_debias3",
                "section": str(row.get("trap_family", "E2b")),
                "lang": str(row["lang"]),
                "debias": 3,
                "single_q_per_req": False,
                "state": row["state"],
                "questions": row["questions"],
            }
        )

    if len(out) != 103:
        raise ValueError(f"Expected 103 total P7 decision cases, got {len(out)}")
    seen_ids = {c["case_id"] for c in out}
    if len(seen_ids) != 103:
        raise ValueError("Duplicate case_ids detected in P7 103-case decision suite")
    return out


def build_p7_speed_batch(
    data_root: Path,
) -> tuple[list[tuple[Any, dict[str, Any]]], list[str], list[int]]:
    """Build exact E1 16-ablation @ ~2000-token batch from `data/raw/e1_probe_suite.jsonl`."""
    suite_rows = read_jsonl(data_root / "e1_probe_suite.jsonl")
    abls = [
        r
        for r in suite_rows
        if r["section"] == "S5" and r.get("is_derived") and int(r["target_state_tokens"]) == 2000
    ]
    if len(abls) != 16:
        raise ValueError(f"Expected 16 S5 derived ablations at 2000 tokens, got {len(abls)}")
    items = [(a["state"], a["questions"]) for a in abls]
    case_ids = [str(a["case_id"]) for a in abls]
    tok_counts = [int(a.get("actual_state_tokens", 2000)) for a in abls]
    return items, case_ids, tok_counts


def _import_p4_modules(repo_root: Path) -> tuple[Any, Any, Any]:
    p4_dir = str((repo_root / "eval" / "p4-writer-pilot-2026-12-03").resolve())
    p4b_dir = str((repo_root / "eval" / "p4b-writer-rerun-2026-12-03").resolve())
    if p4_dir not in sys.path:
        sys.path.insert(0, p4_dir)
    if p4b_dir not in sys.path:
        sys.path.insert(0, p4b_dir)
    import p4_cards
    import p4b_cards
    import p4b_score

    return p4_cards, p4b_cards, p4b_score


def build_p7_causal_cards(
    repo_root: Path,
    p6_run_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Build exact 20 P6 causal writing items (10 EN + 10 RU) using stratified `cards[::20]`."""
    p4_cards, p4b_cards, _ = _import_p4_modules(repo_root)
    cards = p4_cards.build()
    csha = p4_cards.cards_sha(cards)
    if csha != EXPECTED_P4_CARDS_SHA:
        raise ValueError(f"P4 cards SHA mismatch: {csha} != {EXPECTED_P4_CARDS_SHA}")

    selected_10 = cards[::20]
    if len(selected_10) != 10:
        raise ValueError(f"Expected 10 base cards from cards[::20], got {len(selected_10)}")

    p6_refs: dict[str, dict[str, str]] = {"en": {}, "ru": {}}
    if p6_run_dir is not None and p6_run_dir.exists():
        for lang in ("en", "ru"):
            ref_path = p6_run_dir / "raw" / f"out_elephant1_B_{lang}.jsonl"
            if ref_path.exists():
                for r in read_jsonl(ref_path):
                    p6_refs[lang][str(r["card_id"])] = str(r["text"])

    items: list[dict[str, Any]] = []
    for lang in ("en", "ru"):
        for card in selected_10:
            cid = str(card["card_id"])
            items.append(
                {
                    "item_id": f"{cid}_{lang}",
                    "card_id": cid,
                    "lang": lang,
                    "card": card,
                    "messages": p4b_cards.messages_b(card, lang),
                    "p6_reference_text": p6_refs[lang].get(cid),
                }
            )
    if len(items) != 20:
        raise ValueError(f"Expected 20 causal cards (10 EN + 10 RU), got {len(items)}")
    return items


def evaluate_p4b_card(card: dict[str, Any], text: str, lang: str, repo_root: Path) -> dict[str, Any]:
    """Run exact deterministic `p4b_score.score_b` on one generated explanation."""
    _, _, p4b_score = _import_p4_modules(repo_root)
    return p4b_score.score_b(card, text, lang)


# ---------------------------------------------------------------------------
# Zero-Copy Weight Rebinding, Pointer Snapshot, and Unmerged LoRA Isolation
# ---------------------------------------------------------------------------

def _try_import_torch() -> Any | None:
    try:
        import torch

        return torch
    except ImportError:
        return None


def _is_tensor_like(obj: Any) -> bool:
    torch = _try_import_torch()
    if torch is not None and isinstance(obj, torch.Tensor):
        return True
    return (
        obj is not None
        and hasattr(obj, "data_ptr")
        and hasattr(obj, "shape")
        and hasattr(obj, "ndim")
        and hasattr(obj, "numel")
    )


def _unwrap_base_tensor(obj: Any) -> Any:
    """Unwrap Flide `LowRank` wrapper (or return tensor directly)."""
    cur = obj
    while cur is not None and not hasattr(cur, "data_ptr") and hasattr(cur, "base"):
        cur = cur.base
    return cur


def _tensor_shares_slice(child: Any, parent: Any, row_start: int, row_count: int) -> bool:
    """Return True iff `child` is a valid non-meta zero-copy row-slice view of `parent[row_start:row_start+row_count]`."""
    if child is None or parent is None:
        return False
    if getattr(child, "is_meta", False) or getattr(parent, "is_meta", False):
        return False
    if child.numel() == 0 or parent.numel() == 0:
        return False
    if child.ndim != 2 or parent.ndim != 2:
        return False
    if tuple(child.shape) != (row_count, parent.shape[1]):
        return False
    expected_slice = parent[row_start : row_start + row_count]
    if child.data_ptr() != expected_slice.data_ptr():
        return False
    if hasattr(child, "untyped_storage") and hasattr(parent, "untyped_storage"):
        return child.untyped_storage().data_ptr() == parent.untyped_storage().data_ptr()
    return True


def _rebind_module_weight_view(mod: Any, view_tensor: Any) -> None:
    """Attach `view_tensor` to `mod.weight` as a zero-copy view without cloning."""
    torch = _try_import_torch()
    cur = getattr(mod, "weight", None)
    if torch is not None and isinstance(view_tensor, torch.Tensor):
        if cur is None or getattr(cur, "is_meta", False) or not isinstance(cur, torch.nn.Parameter):
            mod.weight = torch.nn.Parameter(view_tensor, requires_grad=False)
        else:
            cur.data = view_tensor
            cur.requires_grad_(False)
    else:
        mod.weight = view_tensor


def _expected_out_rows(mod: Any) -> int:
    if hasattr(mod, "out_features"):
        return int(mod.out_features)
    w = getattr(mod, "weight", None)
    if w is not None and w.ndim >= 1 and w.shape[0] > 0:
        return int(w.shape[0])
    raise ValueError(f"Cannot determine output row count for module {type(mod).__name__}")


def rebind_fused_weights_zerocopy(backbone: Any) -> dict[str, Any]:
    """Inspect all fused projections in `backbone` and zero-copy rebind any freed/detached `causal_lm` weights.

    Checks `gate_up`, `in`, `qkv`, and single projections (`down`, `out`, `o`) across every
    decoder layer in `backbone.layers` against `backbone._w[i]`. Never calls `.clone()`.
    """
    torch = _try_import_torch()
    vram_before_bytes = (
        int(torch.cuda.memory_allocated()) if (torch is not None and torch.cuda.is_available()) else 0
    )

    layers = getattr(backbone, "layers", None)
    w_list = getattr(backbone, "_w", None)
    layer_types = getattr(backbone, "layer_types", None)
    if layers is None or w_list is None:
        return {
            "checked": False,
            "reason": "backbone lacks .layers or ._w",
            "total_checked_tensors": 0,
            "already_shared_tensors_count": 0,
            "rebound_tensors_count": 0,
            "delta_vram_after_rebind_mib": 0.0,
        }

    already_shared = 0
    rebound = 0
    total_checked = 0
    rebound_names: list[str] = []

    for i, layer in enumerate(layers):
        w = w_list[i]
        ltype = layer_types[i] if layer_types is not None else (
            "linear_attention" if hasattr(layer, "linear_attn") else "full_attention"
        )

        # 1. Merged projections: (key, list of (label, module))
        merged_groups: list[tuple[str, list[tuple[str, Any]]]] = []
        mlp = getattr(layer, "mlp", None)
        if mlp is not None and "gate_up" in w and hasattr(mlp, "gate_proj") and hasattr(mlp, "up_proj"):
            merged_groups.append(
                ("gate_up", [(f"layers.{i}.mlp.gate_proj", mlp.gate_proj), (f"layers.{i}.mlp.up_proj", mlp.up_proj)])
            )

        if ltype == "linear_attention" and hasattr(layer, "linear_attn") and "in" in w:
            m = layer.linear_attn
            merged_groups.append(
                (
                    "in",
                    [
                        (f"layers.{i}.linear_attn.in_proj_qkv", m.in_proj_qkv),
                        (f"layers.{i}.linear_attn.in_proj_z", m.in_proj_z),
                        (f"layers.{i}.linear_attn.in_proj_b", m.in_proj_b),
                        (f"layers.{i}.linear_attn.in_proj_a", m.in_proj_a),
                    ],
                )
            )
        elif hasattr(layer, "self_attn") and "qkv" in w:
            m = layer.self_attn
            merged_groups.append(
                (
                    "qkv",
                    [
                        (f"layers.{i}.self_attn.q_proj", m.q_proj),
                        (f"layers.{i}.self_attn.k_proj", m.k_proj),
                        (f"layers.{i}.self_attn.v_proj", m.v_proj),
                    ],
                )
            )

        for key, mod_specs in merged_groups:
            parent = _unwrap_base_tensor(w.get(key))
            if not _is_tensor_like(parent):
                continue
            row_counts = [_expected_out_rows(mod) for _, mod in mod_specs]
            if sum(row_counts) != parent.shape[0]:
                raise RuntimeError(
                    f"Layer {i} fused tensor {key!r} has {parent.shape[0]} rows, "
                    f"but submodule out_features sum to {sum(row_counts)}"
                )
            at = 0
            for (label, mod), n_rows in zip(mod_specs, row_counts):
                total_checked += 1
                if _tensor_shares_slice(getattr(mod, "weight", None), parent, at, n_rows):
                    already_shared += 1
                else:
                    view = parent[at : at + n_rows]
                    _rebind_module_weight_view(mod, view)
                    if not _tensor_shares_slice(mod.weight, parent, at, n_rows):
                        raise RuntimeError(f"Zero-copy rebind verification failed for {label}")
                    rebound += 1
                    rebound_names.append(label)
                at += n_rows

        # 2. Single projections: down, out, o
        single_specs: list[tuple[str, str, Any]] = []
        if mlp is not None and "down" in w and hasattr(mlp, "down_proj"):
            single_specs.append(("down", f"layers.{i}.mlp.down_proj", mlp.down_proj))
        if ltype == "linear_attention" and hasattr(layer, "linear_attn") and "out" in w:
            single_specs.append(("out", f"layers.{i}.linear_attn.out_proj", layer.linear_attn.out_proj))
        elif hasattr(layer, "self_attn") and "o" in w:
            single_specs.append(("o", f"layers.{i}.self_attn.o_proj", layer.self_attn.o_proj))

        for key, label, mod in single_specs:
            parent = _unwrap_base_tensor(w.get(key))
            if not _is_tensor_like(parent):
                continue
            total_checked += 1
            n_rows = _expected_out_rows(mod)
            if _tensor_shares_slice(getattr(mod, "weight", None), parent, 0, n_rows):
                already_shared += 1
            else:
                _rebind_module_weight_view(mod, parent)
                if not _tensor_shares_slice(mod.weight, parent, 0, n_rows):
                    raise RuntimeError(f"Zero-copy single rebind verification failed for {label}")
                rebound += 1
                rebound_names.append(label)

    vram_after_bytes = (
        int(torch.cuda.memory_allocated()) if (torch is not None and torch.cuda.is_available()) else 0
    )
    delta_mib = (vram_after_bytes - vram_before_bytes) / float(2**20)
    return {
        "checked": True,
        "total_checked_tensors": total_checked,
        "already_shared_tensors_count": already_shared,
        "rebound_tensors_count": rebound,
        "rebound_sample": rebound_names[:10],
        "delta_vram_after_rebind_mib": round(delta_mib, 4),
    }


def snapshot_backbone_weight_ptrs(backbone: Any) -> dict[str, int]:
    """Capture `data_ptr()` of every fused tensor in `backbone._w` and underlying linear base weights."""
    ptrs: dict[str, int] = {}
    w_list = getattr(backbone, "_w", None) or []
    for i, w in enumerate(w_list):
        for key in ("gate_up", "down", "in", "out", "qkv", "o", "conv"):
            t = _unwrap_base_tensor(w.get(key))
            if _is_tensor_like(t) and not getattr(t, "is_meta", False) and t.numel() > 0:
                ptrs[f"_w.{i}.{key}"] = int(t.data_ptr())

    layers = getattr(backbone, "layers", None) or []
    for i, layer in enumerate(layers):
        for attr_path in (
            ("mlp", "gate_proj"),
            ("mlp", "up_proj"),
            ("mlp", "down_proj"),
            ("self_attn", "q_proj"),
            ("self_attn", "k_proj"),
            ("self_attn", "v_proj"),
            ("self_attn", "o_proj"),
            ("linear_attn", "in_proj_qkv"),
            ("linear_attn", "in_proj_z"),
            ("linear_attn", "in_proj_b"),
            ("linear_attn", "in_proj_a"),
            ("linear_attn", "out_proj"),
        ):
            parent = getattr(layer, attr_path[0], None)
            mod = getattr(parent, attr_path[1], None) if parent is not None else None
            if mod is None:
                continue
            # Unwrap PEFT LoraLayer `.base_layer` if wrapped
            base_mod = getattr(mod, "base_layer", mod)
            wt = getattr(base_mod, "weight", None)
            if _is_tensor_like(wt) and not getattr(wt, "is_meta", False) and wt.numel() > 0:
                ptrs[f"layers.{i}.{attr_path[0]}.{attr_path[1]}.weight"] = int(wt.data_ptr())
    return ptrs


def set_peft_adapters_enabled(peft_model: Any, enabled: bool) -> int:
    """Imperatively enable/disable all PEFT LoRA adapter layers (safe across PEFT versions).

    Note: `peft_model.disable_adapter()` in modern PEFT is a `@contextmanager` and does
    nothing unless entered with `with`. This helper invokes the imperative
    `enable_adapter_layers()` / `disable_adapter_layers()` methods AND directly verifies
    `mod.disable_adapters` on every LoRA layer.
    """
    if enabled:
        if hasattr(peft_model, "enable_adapter_layers"):
            peft_model.enable_adapter_layers()
    else:
        if hasattr(peft_model, "disable_adapter_layers"):
            peft_model.disable_adapter_layers()

    toggled = 0
    for mod in peft_model.modules():
        if hasattr(mod, "disable_adapters") and (hasattr(mod, "lora_A") or hasattr(mod, "lora_embedding_A")):
            if hasattr(mod, "enable_adapters") and callable(mod.enable_adapters):
                mod.enable_adapters(enabled)
            elif hasattr(mod, "_disable_adapters"):
                mod._disable_adapters = not enabled
            else:
                mod.disable_adapters = not enabled
            if bool(mod.disable_adapters) != (not enabled):
                raise RuntimeError(
                    f"PEFT adapter toggle verification failed on {type(mod).__name__}: "
                    f"expected disable_adapters={not enabled}, got {mod.disable_adapters}"
                )
            toggled += 1
    return toggled


def init_deterministic_lora_b(
    peft_model: Any,
    seed: int = P7_SEED,
    std: float = P7_LORA_B_STD,
    target_dtype: Any = None,
) -> dict[str, Any]:
    """Deterministically set every `lora_B` to `N(0, std^2)` (`seed`) and freeze all params for inference."""
    import torch

    gen = torch.Generator(device="cpu").manual_seed(seed)
    n_a = 0
    n_b = 0
    lora_params = 0
    lora_bytes = 0

    for name, param in sorted(peft_model.named_parameters()):
        param.requires_grad_(False)
        if "lora_A" in name:
            n_a += 1
            if target_dtype is not None and param.dtype != target_dtype:
                param.data = param.data.to(dtype=target_dtype)
            lora_params += int(param.numel())
            lora_bytes += int(param.numel() * param.element_size())
        elif "lora_B" in name:
            n_b += 1
            noise = torch.randn(param.shape, generator=gen, dtype=torch.float32) * float(std)
            dst_dtype = target_dtype if target_dtype is not None else param.dtype
            with torch.no_grad():
                if param.dtype != dst_dtype:
                    param.data = noise.to(device=param.device, dtype=dst_dtype)
                else:
                    param.copy_(noise.to(device=param.device, dtype=param.dtype))
            lora_params += int(param.numel())
            lora_bytes += int(param.numel() * param.element_size())

    peft_model.eval()
    return {
        "n_lora_a_tensors": n_a,
        "n_lora_b_tensors": n_b,
        "lora_param_count": lora_params,
        "lora_mib": round(lora_bytes / float(2**20), 3),
        "lora_seed": seed,
        "lora_b_std": std,
    }


def record_vram_checkpoint(label: str) -> dict[str, Any]:
    """Capture both PyTorch CUDA allocator stats and `nvidia-smi` GPU usage at `label`."""
    import torch

    gib = float(2**30)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        alloc_b = int(torch.cuda.memory_allocated())
        res_b = int(torch.cuda.memory_reserved())
        max_alloc_b = int(torch.cuda.max_memory_allocated())
        max_res_b = int(torch.cuda.max_memory_reserved())
    else:
        alloc_b = res_b = max_alloc_b = max_res_b = 0

    nv_gib = query_nvidia_vram_gib()
    return {
        "checkpoint": label,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "torch_allocated_gib": round(alloc_b / gib, 4),
        "torch_reserved_gib": round(res_b / gib, 4),
        "torch_max_allocated_gib": round(max_alloc_b / gib, 4),
        "torch_max_reserved_gib": round(max_res_b / gib, 4),
        "nvidia_smi_used_gib": round(nv_gib, 4) if nv_gib is not None else None,
    }


# ---------------------------------------------------------------------------
# HTTP Client Probes (identical wire protocol for Phase 1 Ref and Phase 2 SingleProc)
# ---------------------------------------------------------------------------

def _extract_flide_server_ms(headers: httpx.Headers) -> float | None:
    for hdr in ("x-flide-server-time-ms", "x-forward-time-ms", "x-latency-ms", "x-process-time-ms"):
        if hdr in headers:
            try:
                return float(headers[hdr])
            except ValueError:
                pass
    return None


async def run_decision_sweep(
    *,
    base_url: str,
    decision_suite: list[dict[str, Any]],
    out_path: Path,
    tag: str,
    logger: _P7Logger,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Run all 103 P7 decision cases against `{base_url}/v1/systemone` and write `out_path`."""
    url = base_url.rstrip("/") + "/v1/systemone"
    if out_path.exists():
        out_path.unlink()

    t0_all = time.perf_counter()
    n_errors = 0
    limits = httpx.Limits(max_connections=16, max_keepalive_connections=16)

    async with httpx.AsyncClient(timeout=timeout_s, limits=limits) as client:
        for idx, case in enumerate(decision_suite, 1):
            debias = int(case["debias"])
            params = {"debias": debias} if debias > 1 else None
            answers: dict[str, Any] = {}
            q_errors: dict[str, str] = {}
            total_ms = 0.0

            if case["single_q_per_req"]:
                for qid, qspec in case["questions"].items():
                    payload = {"state": case["state"], "questions": {qid: qspec}}
                    t0 = time.perf_counter()
                    try:
                        resp = await client.post(url, json=payload, params=params)
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                        total_ms += dt_ms
                        if resp.status_code != 200:
                            q_errors[qid] = f"HTTP {resp.status_code}: {resp.text[:300]}"
                        else:
                            data = resp.json()
                            raw_ans = data.get("answers", {})
                            diags = data.get("diagnostics", {}) if isinstance(data.get("diagnostics"), dict) else {}
                            answers[qid] = normalize_answer(qspec, raw_ans[qid], diagnostics=diags.get(qid))
                    except Exception as exc:
                        total_ms += (time.perf_counter() - t0) * 1000.0
                        q_errors[qid] = f"{type(exc).__name__}: {exc}"
            else:
                payload = {"state": case["state"], "questions": case["questions"]}
                t0 = time.perf_counter()
                try:
                    resp = await client.post(url, json=payload, params=params)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    total_ms += dt_ms
                    if resp.status_code != 200:
                        q_errors["_all"] = f"HTTP {resp.status_code}: {resp.text[:300]}"
                    else:
                        data = resp.json()
                        raw_ans = data.get("answers", {})
                        diags = data.get("diagnostics", {}) if isinstance(data.get("diagnostics"), dict) else {}
                        for qid, qspec in case["questions"].items():
                            answers[qid] = normalize_answer(qspec, raw_ans[qid], diagnostics=diags.get(qid))
                except Exception as exc:
                    total_ms += (time.perf_counter() - t0) * 1000.0
                    q_errors["_all"] = f"{type(exc).__name__}: {exc}"

            err_str = json.dumps(q_errors, ensure_ascii=False) if q_errors else None
            if err_str is not None:
                n_errors += 1

            row = {
                "tag": tag,
                "case_id": case["case_id"],
                "source": case["source"],
                "section": case["section"],
                "lang": case["lang"],
                "debias": debias,
                "client_wall_ms": total_ms,
                "answers": answers,
                "error": err_str,
            }
            _append_jsonl(out_path, row)
            if idx % 25 == 0 or idx == len(decision_suite):
                logger.log(f"  [{tag}] decisions progress: {idx}/{len(decision_suite)} (errors={n_errors})")

    wall_s = time.perf_counter() - t0_all
    logger.log(f"Finished decision sweep '{tag}': {len(decision_suite)} cases in {wall_s:.2f}s (errors={n_errors})")
    return {"tag": tag, "n_cases": len(decision_suite), "n_errors": n_errors, "wall_s": round(wall_s, 3)}


async def run_speed_benchmark(
    *,
    base_url: str,
    speed_items: list[tuple[Any, dict[str, Any]]],
    case_ids: list[str],
    token_counts: list[int],
    out_path: Path,
    tag: str,
    logger: _P7Logger,
    n_warmup: int = P7_SPEED_WARMUP_RUNS,
    n_timed: int = P7_SPEED_TIMED_RUNS,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    """Run 2 warmup + 5 timed passes of the E1 16-ablation @ ~2000-token batch POST."""
    url = base_url.rstrip("/") + "/v1/systemone"
    if out_path.exists():
        out_path.unlink()

    body = {"requests": [{"state": st, "questions": qs} for st, qs in speed_items]}
    timed_ms: list[float] = []
    n_errors = 0

    async with httpx.AsyncClient(timeout=timeout_s) as client:
        total_runs = n_warmup + n_timed
        for step in range(total_runs):
            is_warmup = step < n_warmup
            t0 = time.perf_counter()
            err_str: str | None = None
            server_ms: float | None = None
            http_status: int | None = None
            n_results = 0
            try:
                resp = await client.post(url, json=body)
                wall_ms = (time.perf_counter() - t0) * 1000.0
                http_status = resp.status_code
                server_ms = _extract_flide_server_ms(resp.headers)
                if resp.status_code != 200:
                    err_str = f"HTTP {resp.status_code}: {resp.text[:300]}"
                else:
                    rjson = resp.json()
                    res_list = rjson if isinstance(rjson, list) else rjson.get("results", rjson.get("responses"))
                    n_results = len(res_list) if isinstance(res_list, list) else 0
                    if n_results != len(speed_items):
                        err_str = f"Expected {len(speed_items)} results, got {n_results}"
            except Exception as exc:
                wall_ms = (time.perf_counter() - t0) * 1000.0
                err_str = f"{type(exc).__name__}: {exc}"

            if err_str is not None:
                n_errors += 1
            elif not is_warmup:
                timed_ms.append(wall_ms)

            row = {
                "tag": tag,
                "run_idx": step,
                "warmup": is_warmup,
                "batch_size": len(speed_items),
                "target_state_tokens": 2000,
                "mean_actual_state_tokens": round(sum(token_counts) / len(token_counts), 1),
                "case_ids": case_ids,
                "http_status": http_status,
                "n_results": n_results,
                "client_wall_ms": wall_ms,
                "server_time_ms": server_ms,
                "error": err_str,
            }
            _append_jsonl(out_path, row)
            kind = "warmup" if is_warmup else "timed"
            logger.log(
                f"  [{tag}] speed {kind} {step + 1}/{total_runs}: "
                f"wall={wall_ms:.1f} ms, server={server_ms} ms, err={err_str}"
            )

    return {"tag": tag, "n_warmup": n_warmup, "n_timed": n_timed, "timed_ms": timed_ms, "n_errors": n_errors}


# ---------------------------------------------------------------------------
# Phase 1: Reference Runner (against external `flide serve --batch-invariant`)
# ---------------------------------------------------------------------------

async def run_ref_phase(
    *,
    base_url: str,
    data_root: Path,
    run_dir: Path,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Execute Phase 1 (`Ref`) against an already-running `flide serve --batch-invariant`."""
    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    logger = _P7Logger(run_dir / "stdout.log")
    try:
        logger.log(f"=== Phase 1 (Ref): base_url={base_url} ===")
        decision_suite = build_p7_decision_suite(data_root)
        speed_items, speed_ids, speed_toks = build_p7_speed_batch(data_root)

        dec_res = await run_decision_sweep(
            base_url=base_url,
            decision_suite=decision_suite,
            out_path=raw_dir / "ref_decisions.jsonl",
            tag="Ref",
            logger=logger,
            timeout_s=timeout_s,
        )
        spd_res = await run_speed_benchmark(
            base_url=base_url,
            speed_items=speed_items,
            case_ids=speed_ids,
            token_counts=speed_toks,
            out_path=raw_dir / "ref_speed.jsonl",
            tag="Ref",
            logger=logger,
            timeout_s=max(timeout_s, 180.0),
        )
        summary = {"phase": "ref", "decisions": dec_res, "speed": spd_res}
        logger.log(f"Phase 1 (Ref) complete: {json.dumps(summary)}")
        return summary
    finally:
        logger.close()


# ---------------------------------------------------------------------------
# Phase 2: Single-Process Engine + Causal Generation (Path A / Path B) + LoRA
# ---------------------------------------------------------------------------

def _pick_free_port(preferred: int = 8002) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])


def _wait_for_inproc_server(base_url: str, timeout_s: float = 60.0) -> None:
    deadline = time.time() + timeout_s
    health_url = base_url.rstrip("/") + "/health"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.2)
    raise TimeoutError(f"In-process Flide server {health_url} did not become ready within {timeout_s}s")


def _warmup_http_endpoint(base_url: str, logger: _P7Logger) -> None:
    endpoint = base_url.rstrip("/") + "/v1/systemone"
    warmup_noul = {"warm": {"type": "noul", "instructions": "Is this a warm-up check?"}}
    warmup_choice = {
        "warm_c": {
            "type": "choice",
            "instructions": "Select priority.",
            "criteria": {"low": "Low", "medium": "Medium", "high": "High"},
        }
    }
    single_body = json.dumps({"state": {"ping": "warmup"}, "questions": warmup_noul}).encode("utf-8")
    batch_body = json.dumps(
        {"requests": [{"state": {"ping": f"warmup_{i}"}, "questions": warmup_noul} for i in range(4)]}
    ).encode("utf-8")
    debias3_body = json.dumps({"state": {"ping": "warmup_db3"}, "questions": warmup_choice}).encode("utf-8")

    for label, url, payload in (
        ("single", endpoint, single_body),
        ("batch4", endpoint, batch_body),
        ("choice_debias3", endpoint + "?debias=3", debias3_body),
    ):
        t0 = time.perf_counter()
        req = urllib.request.Request(
            url, data=payload, headers={"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            if resp.status != 200:
                raise RuntimeError(f"In-process warmup {label} failed with HTTP {resp.status}")
            _ = resp.read()
        logger.log(f"In-process warmup {label} completed in {(time.perf_counter() - t0) * 1000.0:.1f} ms")


def _render_chat_prompt(tok: Any, messages: list[dict[str, str]]) -> str:
    kw = {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}
    try:
        return str(tok.apply_chat_template(messages, **kw))
    except Exception:
        merged = [{"role": "user", "content": messages[0]["content"] + "\n\n" + messages[1]["content"]}]
        return str(tok.apply_chat_template(merged, **kw))


def _load_causal_tokenizer_and_gen_config(model_dir: Path, causal_lm: Any, logger: _P7Logger) -> Any:
    from transformers import AutoTokenizer, GenerationConfig

    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    try:
        gen_cfg = GenerationConfig.from_pretrained(str(model_dir), local_files_only=True)
        # Ensure clean greedy decoding without sampling overrides
        gen_cfg.do_sample = False
        for attr in ("temperature", "top_p", "top_k"):
            if hasattr(gen_cfg, attr):
                setattr(gen_cfg, attr, None)
        causal_lm.generation_config = gen_cfg
        logger.log(f"Loaded GenerationConfig from {model_dir} (eos_token_id={gen_cfg.eos_token_id})")
    except Exception as exc:
        logger.log(f"Note: could not load GenerationConfig from {model_dir} ({exc}); using tokenizer eos={tok.eos_token_id}")
    return tok


def _path_a_forward_and_generate(
    *,
    model: Any,
    raw_causal_lm: Any,
    tok: Any,
    prompt: str,
    device: Any,
    max_new_tokens: int = P7_MAX_NEW_TOKENS,
) -> tuple[str, int, float, Any]:
    """Run 1st-step logit probe + greedy generation on Path A (`causal_lm` or PEFT-wrapped `causal_lm`)."""
    import torch

    enc = tok([prompt], return_tensors="pt", padding=False, add_special_tokens=False)
    enc = {k: v.to(device) for k, v in enc.items()}
    prompt_len = int(enc["input_ids"].shape[1])

    with torch.inference_mode():
        fwd_out = model(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            use_cache=False,
        )
        first_logits = fwd_out.logits[0, -1, :].detach().float().cpu()
        del fwd_out

        gen_kwargs: dict[str, Any] = {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "pad_token_id": tok.pad_token_id,
            "use_cache": True,
        }
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            out_ids = model.generate(**gen_kwargs)
        except (TypeError, AttributeError):
            if model is raw_causal_lm:
                raise
            # PEFT modifies linear layers in-place on `raw_causal_lm`, so calling
            # `raw_causal_lm.generate` executes the exact same active LoRA adapters.
            out_ids = raw_causal_lm.generate(**gen_kwargs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        gen_ms = (time.perf_counter() - t0) * 1000.0

    new_ids = out_ids[0, prompt_len:]
    gen_tokens = int((new_ids != tok.pad_token_id).sum().item())
    text = str(tok.decode(new_ids, skip_special_tokens=True))
    del enc, out_ids, new_ids
    return text, gen_tokens, gen_ms, first_logits


def _path_b_forward_and_generate(
    *,
    backbone: Any,
    tok: Any,
    prompt: str,
    device: Any,
    max_new_tokens: int = P7_MAX_NEW_TOKENS,
) -> tuple[str, int, float, Any]:
    """Fallback Path B: native causal greedy decoding over `engine.backbone.forward(batch)` + `output_head()`."""
    import torch
    import torch.nn.functional as F
    from flide.backbones.pack import Job, pack
    from flide.formats.base import FINAL, Read

    ids: list[int] = list(tok.encode(prompt, add_special_tokens=False))
    if len(ids) < 2:
        raise ValueError("Prompt too short for Path B causal decode")

    head_w, head_b = backbone.output_head()
    eos_ids: set[int] = set()
    if tok.eos_token_id is not None:
        eos_ids.add(int(tok.eos_token_id))
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    generated: list[int] = []
    first_logits: Any = None

    def _next_logits(seq: list[int]) -> torch.Tensor:
        job = Job(
            prefix=seq[:-1],
            suffixes=[[seq[-1]]],
            reads=[(Read(FINAL, None, 0),)],
            blocks=False,
        )
        batch = pack([job], device)
        h = backbone.forward(batch)[FINAL]  # [1, hidden]
        return F.linear(h, head_w, head_b)[0]

    with torch.inference_mode():
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        cur = list(ids)
        for step in range(max_new_tokens):
            logits = _next_logits(cur)
            if step == 0:
                first_logits = logits.detach().float().cpu()
            nxt = int(torch.argmax(logits).item())
            if nxt in eos_ids:
                break
            generated.append(nxt)
            cur.append(nxt)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        gen_ms = (time.perf_counter() - t0) * 1000.0

    text = str(tok.decode(generated, skip_special_tokens=True))
    return text, len(generated), gen_ms, first_logits


class _PathBLoraController:
    """Unmerged LoRA toggle for Path B (`flide.lora.LowRank` wrapped over `backbone._w` without modifying base)."""

    def __init__(self, backbone: Any, r: int = P7_LORA_R, alpha: int = P7_LORA_ALPHA, seed: int = P7_SEED, std: float = P7_LORA_B_STD) -> None:
        import math
        import torch
        from flide.lora import LowRank

        self.backbone = backbone
        self._saved_base: list[dict[str, Any]] = []
        self._wrapped: list[dict[str, Any]] = []
        self.active = False

        gen = torch.Generator(device="cpu").manual_seed(seed)
        scale = float(alpha) / float(r)
        n_attached = 0
        lora_params = 0
        lora_bytes = 0

        for i, w in enumerate(backbone._w):
            base_map: dict[str, Any] = {}
            wrap_map: dict[str, Any] = {}
            for key in ("gate_up", "down", "qkv", "o"):
                if key not in w or not isinstance(w[key], torch.Tensor):
                    continue
                t = w[key]
                out_dim, in_dim = int(t.shape[0]), int(t.shape[1])
                bound = 1.0 / math.sqrt(in_dim)
                A = (torch.rand((r, in_dim), generator=gen, dtype=torch.float32) * 2.0 - 1.0) * bound
                B = torch.randn((out_dim, r), generator=gen, dtype=torch.float32) * float(std) * scale
                A_dev = A.to(device=t.device, dtype=t.dtype)
                B_dev = B.to(device=t.device, dtype=t.dtype)
                base_map[key] = t
                wrap_map[key] = LowRank(t, A_dev, B_dev)
                n_attached += 1
                lora_params += int(A_dev.numel() + B_dev.numel())
                lora_bytes += int((A_dev.numel() + B_dev.numel()) * A_dev.element_size())
            self._saved_base.append(base_map)
            self._wrapped.append(wrap_map)

        self.stats = {
            "n_lora_a_tensors": n_attached,
            "n_lora_b_tensors": n_attached,
            "lora_param_count": lora_params,
            "lora_mib": round(lora_bytes / float(2**20), 3),
            "lora_seed": seed,
            "lora_b_std": std,
        }

    def set_enabled(self, enabled: bool) -> int:
        src = self._wrapped if enabled else self._saved_base
        count = 0
        for i, mapping in enumerate(src):
            for key, val in mapping.items():
                self.backbone._w[i][key] = val
                count += 1
        self.active = enabled
        return count


def run_single_process_phase(
    *,
    model_dir: Path,
    data_root: Path,
    repo_root: Path,
    run_dir: Path,
    p6_run_dir: Path | None = None,
    device: str = "cuda:0",
    port: int = 8002,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Execute Phase 2 (`SingleProc`) inside ONE clean Python process on ONE copy of weights."""
    import torch
    import uvicorn
    from flide import formats
    from flide.api.serve import default_name
    from flide.api.server import create_app
    from flide.runtime.engine import Engine, model_config, resolve_model
    from flide.runtime.online import Batcher

    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    logger = _P7Logger(run_dir / "stdout.log")

    vram_checkpoints: list[dict[str, Any]] = []
    p7_meta: dict[str, Any] = {
        "model_dir": str(model_dir),
        "device": device,
        "batch_invariant": True,
        "lora_r": P7_LORA_R,
        "lora_alpha": P7_LORA_ALPHA,
        "lora_seed": P7_SEED,
        "lora_b_std": P7_LORA_B_STD,
        "lora_target_modules": list(P7_LORA_TARGET_MODULES),
        "max_new_tokens": P7_MAX_NEW_TOKENS,
        "merge_adapter_called": False,
    }

    server: Any = None
    srv_thread: threading.Thread | None = None

    try:
        logger.log(f"=== Phase 2 (SingleProc): loading Flide Engine in-process from {model_dir} ===")
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        resolved = resolve_model(str(model_dir))
        family = formats.detect(resolved, model_config(resolved), None)
        t_load0 = time.perf_counter()
        engine = Engine(
            resolved,
            format=family.name,
            device=device,
            dtype=None,
            budget=None,
            backbone_options={"cuda_graphs": True, "quantize": None, "tp": 1},
            session_cache_gb=0.0,
            session_min_tokens=None,
            batch_invariant=True,
        )
        load_s = time.perf_counter() - t_load0
        p7_meta["flide_load_seconds"] = round(load_s, 2)
        p7_meta["flide_format"] = family.name
        p7_meta["backbone_class"] = type(engine.backbone).__name__
        p7_meta["causal_lm_class"] = type(engine.backbone.causal_lm).__name__
        logger.log(
            f"Flide Engine loaded in {load_s:.1f}s (format={family.name}, "
            f"backbone={p7_meta['backbone_class']}, causal_lm={p7_meta['causal_lm_class']})"
        )

        # Start in-process uvicorn server wrapping the exact same `engine` & `batcher`
        actual_port = _pick_free_port(port)
        batcher = Batcher(engine, planners=4, window_ms=0.0, gather_ms=None)
        app = create_app(engine, model_name=default_name(str(model_dir)), batcher=batcher)
        uv_cfg = uvicorn.Config(app, host="127.0.0.1", port=actual_port, log_level="warning", access_log=False)
        server = uvicorn.Server(uv_cfg)
        server.install_signal_handlers = lambda: None  # safe inside background thread
        srv_thread = threading.Thread(target=server.run, name="p7-inproc-uvicorn", daemon=True)
        srv_thread.start()

        base_url = f"http://127.0.0.1:{actual_port}"
        _wait_for_inproc_server(base_url, timeout_s=60.0)
        _warmup_http_endpoint(base_url, logger)

        # VRAM Checkpoint #1: after Flide load + warmup
        cp1 = record_vram_checkpoint("after_flide_load")
        vram_checkpoints.append(cp1)
        logger.log(f"VRAM CP#1 (after_flide_load): {json.dumps(cp1)}")

        # Prepare suites
        decision_suite = build_p7_decision_suite(data_root)
        speed_items, speed_ids, speed_toks = build_p7_speed_batch(data_root)
        causal_cards = build_p7_causal_cards(repo_root, p6_run_dir=p6_run_dir)

        # Step 1: S1_pre (103 decisions before LoRA & generation)
        asyncio.run(
            run_decision_sweep(
                base_url=base_url,
                decision_suite=decision_suite,
                out_path=raw_dir / "s1_pre_decisions.jsonl",
                tag="S1_pre",
                logger=logger,
                timeout_s=timeout_s,
            )
        )

        # Step 2: Single-process speed benchmark (16 ablations @ ~2000 tokens)
        asyncio.run(
            run_speed_benchmark(
                base_url=base_url,
                speed_items=speed_items,
                case_ids=speed_ids,
                token_counts=speed_toks,
                out_path=raw_dir / "single_speed.jsonl",
                tag="SingleProc",
                logger=logger,
                timeout_s=max(timeout_s, 180.0),
            )
        )

        # VRAM Checkpoint #2: after 16-ablation batch
        cp2 = record_vram_checkpoint("after_ablation_batch")
        vram_checkpoints.append(cp2)
        logger.log(f"VRAM CP#2 (after_ablation_batch): {json.dumps(cp2)}")

        # Step 3: Zero-copy weight rebind inspection + data_ptr snapshot
        rebind_info = rebind_fused_weights_zerocopy(engine.backbone)
        p7_meta["zerocopy_rebind"] = rebind_info
        p7_meta["rebound_tensors_count"] = int(rebind_info["rebound_tensors_count"])
        p7_meta["already_shared_tensors_count"] = int(rebind_info["already_shared_tensors_count"])
        p7_meta["delta_vram_after_rebind_mib"] = float(rebind_info["delta_vram_after_rebind_mib"])
        logger.log(f"Zero-copy rebind audit: {json.dumps(rebind_info)}")

        base_ptrs_before = snapshot_backbone_weight_ptrs(engine.backbone)
        p7_meta["n_tracked_base_weight_ptrs"] = len(base_ptrs_before)

        # Step 4: Causal writing WITHOUT LoRA (20 cards: 10 EN + 10 RU) — Path A with Path B fallback
        causal_lm = engine.backbone.causal_lm
        bb_device = getattr(engine.backbone, "device", None) or torch.device(device)
        bb_dtype = getattr(engine.backbone, "dtype", None) or next(causal_lm.parameters()).dtype
        tok = _load_causal_tokenizer_and_gen_config(model_dir, causal_lm, logger)
        prompts = {item["item_id"]: _render_chat_prompt(tok, item["messages"]) for item in causal_cards}

        chosen_path = "path_a_hf_zerocopy"
        base_first_logits: dict[str, Any] = {}
        base_texts: dict[str, str] = {}
        causal_base_path = raw_dir / "causal_base.jsonl"
        if causal_base_path.exists():
            causal_base_path.unlink()

        try:
            logger.log(f"Starting Path A causal generation without LoRA ({len(causal_cards)} cards)...")
            for idx, item in enumerate(causal_cards, 1):
                iid = item["item_id"]
                text, n_tok, gen_ms, f_logits = _path_a_forward_and_generate(
                    model=causal_lm,
                    raw_causal_lm=causal_lm,
                    tok=tok,
                    prompt=prompts[iid],
                    device=bb_device,
                    max_new_tokens=P7_MAX_NEW_TOKENS,
                )
                base_first_logits[iid] = f_logits
                base_texts[iid] = text
                p4b_res = evaluate_p4b_card(item["card"], text, item["lang"], repo_root)
                p6_ref = item.get("p6_reference_text")
                tok_per_s = (n_tok / (gen_ms / 1000.0)) if gen_ms > 0.0 else 0.0
                _append_jsonl(
                    causal_base_path,
                    {
                        "item_id": iid,
                        "card_id": item["card_id"],
                        "lang": item["lang"],
                        "path": chosen_path,
                        "gen_tokens": n_tok,
                        "gen_ms": round(gen_ms, 2),
                        "tok_per_s": round(tok_per_s, 2),
                        "hit_limit": bool(n_tok >= P7_MAX_NEW_TOKENS),
                        "exact_match_p6": (text == p6_ref) if p6_ref is not None else None,
                        "p4b_checks": {
                            "format_ok": bool(p4b_res["format_ok"]),
                            "refs_valid": bool(p4b_res["refs_valid"]),
                            "decision_ok": bool(p4b_res["decision_ok"]),
                            "all_facts_correct": bool(p4b_res["all_facts_correct"]),
                            "facts_n": int(p4b_res["facts_n"]),
                            "facts_correct": int(p4b_res["facts_correct"]),
                            "trap_n": int(p4b_res["trap_n"]),
                            "trap_correct": int(p4b_res["trap_correct"]),
                            "contrast_ok": bool(p4b_res["contrast_ok"]),
                            "note_ok": bool(p4b_res["note_ok"]),
                            "bullets_n": int(p4b_res["bullets_n"]),
                            "lang_ok_n": int(p4b_res["lang_ok_n"]),
                            "extra_numbers": bool(p4b_res["extra_numbers"]),
                            "thinking_leak": bool(p4b_res["thinking_leak"]),
                        },
                        "text": text,
                        "error": None,
                    },
                )
                if idx % 5 == 0 or idx == len(causal_cards):
                    logger.log(
                        f"  [causal_base:{chosen_path}] {idx}/{len(causal_cards)} "
                        f"({iid}: {n_tok} tok, {gen_ms:.0f} ms, {tok_per_s:.1f} tok/s)"
                    )
        except Exception as exc_a:
            p7_meta["path_a_error"] = f"{type(exc_a).__name__}: {exc_a}\n{traceback.format_exc()[-1500:]}"
            logger.log(f"Path A failed ({type(exc_a).__name__}: {exc_a}); switching to Path B (flide native causal)...")
            chosen_path = "path_b_flide_native"
            base_first_logits.clear()
            base_texts.clear()
            if causal_base_path.exists():
                causal_base_path.unlink()
            for idx, item in enumerate(causal_cards, 1):
                iid = item["item_id"]
                text, n_tok, gen_ms, f_logits = _path_b_forward_and_generate(
                    backbone=engine.backbone,
                    tok=tok,
                    prompt=prompts[iid],
                    device=bb_device,
                    max_new_tokens=P7_MAX_NEW_TOKENS,
                )
                base_first_logits[iid] = f_logits
                base_texts[iid] = text
                p4b_res = evaluate_p4b_card(item["card"], text, item["lang"], repo_root)
                p6_ref = item.get("p6_reference_text")
                tok_per_s = (n_tok / (gen_ms / 1000.0)) if gen_ms > 0.0 else 0.0
                _append_jsonl(
                    causal_base_path,
                    {
                        "item_id": iid,
                        "card_id": item["card_id"],
                        "lang": item["lang"],
                        "path": chosen_path,
                        "gen_tokens": n_tok,
                        "gen_ms": round(gen_ms, 2),
                        "tok_per_s": round(tok_per_s, 2),
                        "hit_limit": bool(n_tok >= P7_MAX_NEW_TOKENS),
                        "exact_match_p6": (text == p6_ref) if p6_ref is not None else None,
                        "p4b_checks": {
                            "format_ok": bool(p4b_res["format_ok"]),
                            "refs_valid": bool(p4b_res["refs_valid"]),
                            "decision_ok": bool(p4b_res["decision_ok"]),
                            "all_facts_correct": bool(p4b_res["all_facts_correct"]),
                            "facts_n": int(p4b_res["facts_n"]),
                            "facts_correct": int(p4b_res["facts_correct"]),
                            "trap_n": int(p4b_res["trap_n"]),
                            "trap_correct": int(p4b_res["trap_correct"]),
                            "contrast_ok": bool(p4b_res["contrast_ok"]),
                            "note_ok": bool(p4b_res["note_ok"]),
                            "bullets_n": int(p4b_res["bullets_n"]),
                            "lang_ok_n": int(p4b_res["lang_ok_n"]),
                            "extra_numbers": bool(p4b_res["extra_numbers"]),
                            "thinking_leak": bool(p4b_res["thinking_leak"]),
                        },
                        "text": text,
                        "error": None,
                    },
                )
                if idx % 5 == 0 or idx == len(causal_cards):
                    logger.log(
                        f"  [causal_base:{chosen_path}] {idx}/{len(causal_cards)} "
                        f"({iid}: {n_tok} tok, {gen_ms:.0f} ms, {tok_per_s:.1f} tok/s)"
                    )

        p7_meta["chosen_path"] = chosen_path

        # VRAM Checkpoint #3: after 20 causal generations without LoRA
        cp3 = record_vram_checkpoint("after_causal_base")
        vram_checkpoints.append(cp3)
        logger.log(f"VRAM CP#3 (after_causal_base): {json.dumps(cp3)}")

        # Step 5: Attach UNMERGED LoRA (`r=16, alpha=32, seed=20261205, lora_B std=0.01`, NO merge!)
        peft_model: Any = None
        path_b_lora: _PathBLoraController | None = None

        if chosen_path == "path_a_hf_zerocopy":
            from peft import LoraConfig, TaskType, get_peft_model

            torch.manual_seed(P7_SEED)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(P7_SEED)
            lora_cfg = LoraConfig(
                r=P7_LORA_R,
                lora_alpha=P7_LORA_ALPHA,
                lora_dropout=0.0,
                bias="none",
                target_modules=list(P7_LORA_TARGET_MODULES),
                task_type=TaskType.CAUSAL_LM,
            )
            peft_model = get_peft_model(causal_lm, lora_cfg)
            lora_stats = init_deterministic_lora_b(
                peft_model,
                seed=P7_SEED,
                std=P7_LORA_B_STD,
                target_dtype=bb_dtype,
            )
            p7_meta["lora_stats"] = lora_stats
            n_toggled_off = set_peft_adapters_enabled(peft_model, False)
            p7_meta["n_lora_modules"] = n_toggled_off
            logger.log(f"Attached unmerged PEFT LoRA: {json.dumps(lora_stats)}, toggled_off={n_toggled_off}")
        else:
            path_b_lora = _PathBLoraController(
                engine.backbone, r=P7_LORA_R, alpha=P7_LORA_ALPHA, seed=P7_SEED, std=P7_LORA_B_STD
            )
            p7_meta["lora_stats"] = path_b_lora.stats
            n_toggled_off = path_b_lora.set_enabled(False)
            p7_meta["n_lora_modules"] = n_toggled_off
            logger.log(f"Attached unmerged Path-B LowRank LoRA: {json.dumps(path_b_lora.stats)}")

        base_ptrs_after_attach = snapshot_backbone_weight_ptrs(engine.backbone)
        ptrs_unchanged_attach = base_ptrs_after_attach == base_ptrs_before
        p7_meta["base_weight_ptrs_unchanged_after_attach"] = ptrs_unchanged_attach
        logger.log(f"Base weight data_ptr invariance after LoRA attach: {ptrs_unchanged_attach}")

        # VRAM Checkpoint #4: after LoRA attach
        cp4 = record_vram_checkpoint("after_lora_attach")
        vram_checkpoints.append(cp4)
        logger.log(f"VRAM CP#4 (after_lora_attach): {json.dumps(cp4)}")

        # Step 6: S2_lora_idle (103 decisions with LoRA attached & DISABLED)
        asyncio.run(
            run_decision_sweep(
                base_url=base_url,
                decision_suite=decision_suite,
                out_path=raw_dir / "s2_lora_idle_decisions.jsonl",
                tag="S2_lora_idle",
                logger=logger,
                timeout_s=timeout_s,
            )
        )

        # Step 7: Causal generation WITH LoRA ENABLED (20 cards + first-step logit diff check)
        if chosen_path == "path_a_hf_zerocopy":
            n_on = set_peft_adapters_enabled(peft_model, True)
        else:
            assert path_b_lora is not None
            n_on = path_b_lora.set_enabled(True)
        logger.log(f"Enabled LoRA ({n_on} modules); running 20 causal generations with LoRA ON...")

        causal_lora_path = raw_dir / "causal_lora_on.jsonl"
        if causal_lora_path.exists():
            causal_lora_path.unlink()

        max_logit_diff_all = 0.0
        for idx, item in enumerate(causal_cards, 1):
            iid = item["item_id"]
            if chosen_path == "path_a_hf_zerocopy":
                text, n_tok, gen_ms, f_logits = _path_a_forward_and_generate(
                    model=peft_model,
                    raw_causal_lm=causal_lm,
                    tok=tok,
                    prompt=prompts[iid],
                    device=bb_device,
                    max_new_tokens=P7_MAX_NEW_TOKENS,
                )
            else:
                text, n_tok, gen_ms, f_logits = _path_b_forward_and_generate(
                    backbone=engine.backbone,
                    tok=tok,
                    prompt=prompts[iid],
                    device=bb_device,
                    max_new_tokens=P7_MAX_NEW_TOKENS,
                )

            logit_diff = float((f_logits - base_first_logits[iid]).abs().max().item())
            max_logit_diff_all = max(max_logit_diff_all, logit_diff)
            tok_per_s = (n_tok / (gen_ms / 1000.0)) if gen_ms > 0.0 else 0.0
            _append_jsonl(
                causal_lora_path,
                {
                    "item_id": iid,
                    "card_id": item["card_id"],
                    "lang": item["lang"],
                    "path": chosen_path,
                    "gen_tokens": n_tok,
                    "gen_ms": round(gen_ms, 2),
                    "tok_per_s": round(tok_per_s, 2),
                    "first_step_max_abs_logit_diff": logit_diff,
                    "text_changed_vs_base": bool(text != base_texts[iid]),
                    "text": text,
                    "error": None,
                },
            )
            if idx % 5 == 0 or idx == len(causal_cards):
                logger.log(
                    f"  [causal_lora_on] {idx}/{len(causal_cards)} "
                    f"({iid}: logit_diff={logit_diff:.4f}, changed={text != base_texts[iid]})"
                )
        p7_meta["max_abs_logit_diff_causal"] = max_logit_diff_all
        logger.log(f"Finished causal_lora_on: max_abs_logit_diff_causal={max_logit_diff_all:.6f}")

        # Step 8: Disable LoRA again -> S3_post_gen (103 decisions AFTER LoRA generation)
        if chosen_path == "path_a_hf_zerocopy":
            set_peft_adapters_enabled(peft_model, False)
        else:
            assert path_b_lora is not None
            path_b_lora.set_enabled(False)

        base_ptrs_after_gen = snapshot_backbone_weight_ptrs(engine.backbone)
        ptrs_unchanged_post = base_ptrs_after_gen == base_ptrs_before
        p7_meta["base_weight_ptrs_unchanged_after_gen"] = ptrs_unchanged_post
        p7_meta["base_weight_ptrs_unchanged"] = bool(ptrs_unchanged_attach and ptrs_unchanged_post)
        logger.log(f"Base weight data_ptr invariance after LoRA gen: {ptrs_unchanged_post}")

        asyncio.run(
            run_decision_sweep(
                base_url=base_url,
                decision_suite=decision_suite,
                out_path=raw_dir / "s3_post_gen_decisions.jsonl",
                tag="S3_post_gen",
                logger=logger,
                timeout_s=timeout_s,
            )
        )

        # VRAM Checkpoint #5: final peak after S3_post_gen
        cp5 = record_vram_checkpoint("after_s3_post_gen")
        vram_checkpoints.append(cp5)
        logger.log(f"VRAM CP#5 (after_s3_post_gen): {json.dumps(cp5)}")

        vram_payload = {
            "checkpoints": vram_checkpoints,
            "peak_torch_max_allocated_gib": max(c["torch_max_allocated_gib"] for c in vram_checkpoints),
            "peak_torch_max_reserved_gib": max(c["torch_max_reserved_gib"] for c in vram_checkpoints),
            "peak_nvidia_smi_used_gib": (
                max(c["nvidia_smi_used_gib"] for c in vram_checkpoints if c["nvidia_smi_used_gib"] is not None)
                if any(c["nvidia_smi_used_gib"] is not None for c in vram_checkpoints)
                else None
            ),
        }
        (raw_dir / "vram_checkpoints.json").write_text(
            json.dumps(vram_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        (raw_dir / "p7_meta.json").write_text(
            json.dumps(p7_meta, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        logger.log("Phase 2 (SingleProc) complete.")
        return {"phase": "single_process", "meta": p7_meta, "vram": vram_payload}
    finally:
        if server is not None:
            server.should_exit = True
        if srv_thread is not None:
            srv_thread.join(timeout=10.0)
        gc.collect()
        logger.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute Probe P7 Phase 1 (ref) or Phase 2 (single_process).")
    parser.add_argument("--phase", choices=["ref", "single_process"], required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--base-url", default="http://127.0.0.1:8001", help="Phase 1 Ref Flide server URL.")
    parser.add_argument("--model-dir", type=Path, default=Path("/content/models/elephant-1"))
    parser.add_argument("--p6-run-dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--port", type=int, default=8002, help="In-process uvicorn port for Phase 2.")
    parser.add_argument("--timeout-s", type=float, default=120.0)
    args = parser.parse_args()

    if args.phase == "ref":
        asyncio.run(
            run_ref_phase(
                base_url=args.base_url,
                data_root=args.data_root,
                run_dir=args.run_dir,
                timeout_s=args.timeout_s,
            )
        )
    else:
        p6_dir = args.p6_run_dir
        if p6_dir is None:
            candidate = args.repo_root / "runs" / "2026-12-04_P6_elephant_writer"
            if candidate.exists():
                p6_dir = candidate
        run_single_process_phase(
            model_dir=args.model_dir,
            data_root=args.data_root,
            repo_root=args.repo_root,
            run_dir=args.run_dir,
            p6_run_dir=p6_dir,
            device=args.device,
            port=args.port,
            timeout_s=args.timeout_s,
        )


if __name__ == "__main__":
    main()
