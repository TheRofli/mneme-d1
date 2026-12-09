"""Pilot P6 remote Colab GPU runner: evaluates baselabs/elephant-1 causal text generation on P4b Task B (EN + RU)."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ELEPHANT_REPO = "baselabs/elephant-1"
ELEPHANT_REV = "2e80345f1e41b2c1eaff8ae2538c0ac657210c44"
EXPECTED_CARDS_SHA = "259739a2b867c534963c4666147fdfbed146ee7d43891314998c126d697d3408"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _capture(cmd: list[str], timeout: int = 60) -> str:
    try:
        r = subprocess.run(cmd, text=True, capture_output=True, timeout=timeout)
        return (r.stdout or "") + (("\n" + r.stderr) if r.stderr else "")
    except Exception as exc:
        return f"<error: {exc}>"


def main() -> None:
    parser = argparse.ArgumentParser(description="Pilot P6: elephant-1 causal writer evaluation on P4b Task B.")
    parser.add_argument("--model-dir", type=Path, default=Path("/content/models/elephant-1"))
    parser.add_argument("--p4-dir", type=Path, default=Path("/content/p6/p4"))
    parser.add_argument("--p4b-dir", type=Path, default=Path("/content/p6/p4b"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--git-commit", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    args.run_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = args.run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    log_f = (args.run_dir / "stdout.log").open("a", encoding="utf-8", newline="\n")

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    try:
        # 1. Download pinned elephant-1 revision & verify SHA
        from huggingface_hub import HfApi, snapshot_download

        api = HfApi()
        info = api.model_info(ELEPHANT_REPO, revision=ELEPHANT_REV)
        if info.sha != ELEPHANT_REV:
            raise RuntimeError(f"HF revision mismatch: expected {ELEPHANT_REV}, got {info.sha}")
        log(f"Verified HF revision {ELEPHANT_REPO}@{info.sha}")
        args.model_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(repo_id=ELEPHANT_REPO, revision=ELEPHANT_REV, local_dir=str(args.model_dir))

        hash_lines = [f"# repo={ELEPHANT_REPO}", f"# resolved_sha={info.sha}"]
        for fn in ("model.safetensors", "config.json", "readout.json"):
            p = args.model_dir / fn
            if p.exists():
                d = _sha256(p)
                hash_lines.append(f"{d}  {fn}")
                log(f"SHA256 {fn}: {d}")
        (args.run_dir / "model_hashes.sha256").write_text("\n".join(hash_lines) + "\n", encoding="utf-8")

        # 2. Metadata files (G4 compliance)
        cfg = {
            "pilot": "P6",
            "model": ELEPHANT_REPO,
            "revision": ELEPHANT_REV,
            "mode": "causal_generation_zero_shot",
            "dtype": "bfloat16",
            "do_sample": False,
            "enable_thinking": False,
            "max_new_tokens": 600,
            "batch_size": args.batch_size,
            "tasks": ["B_en", "B_ru"],
            "cards_seed": 20261203,
            "expected_cards_sha": EXPECTED_CARDS_SHA,
        }
        (args.run_dir / "config.yaml").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        (args.run_dir / "cmd.txt").write_text(" ".join(sys.argv) + "\n", encoding="utf-8")
        (args.run_dir / "seed.txt").write_text("20261203\n", encoding="utf-8")
        (args.run_dir / "git_commit.txt").write_text(args.git_commit + "\n", encoding="utf-8")

        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

        env_txt = "\n".join([
            "=== nvidia-smi ===", _capture(["nvidia-smi"]),
            "=== python ===", sys.version,
            "=== torch / transformers ===", f"torch={torch.__version__} cuda={torch.version.cuda} transformers={transformers.__version__} gpu={torch.cuda.get_device_name(0)}",
            "=== pip freeze ===", _capture([sys.executable, "-m", "pip", "freeze"]),
        ])
        (args.run_dir / "env.txt").write_text(env_txt + "\n", encoding="utf-8")

        # 3. Load exact P4b cards and verify cards_sha
        sys.path.insert(0, str(args.p4_dir))
        sys.path.insert(0, str(args.p4b_dir))
        import p4_cards
        import p4b_cards

        cards = p4_cards.build()
        csha = p4_cards.cards_sha(cards)
        log(f"Built {len(cards)} cards; sha256={csha}")
        assert csha == EXPECTED_CARDS_SHA, f"Card SHA mismatch: {csha} != {EXPECTED_CARDS_SHA}"

        def render(tok: Any, m: list[dict[str, str]]) -> tuple[str, str]:
            kw = dict(tokenize=False, add_generation_prompt=True, enable_thinking=False)
            try:
                return tok.apply_chat_template(m, **kw), "system"
            except Exception as exc:
                m2 = [{"role": "user", "content": m[0]["content"] + "\n\n" + m[1]["content"]}]
                return tok.apply_chat_template(m2, **kw), "merged:" + type(exc).__name__

        # 4. Load baselabs/elephant-1 in standard CAUSAL generation mode (NO install_noncausal!)
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(str(args.model_dir))
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        try:
            model = AutoModelForCausalLM.from_pretrained(str(args.model_dir), dtype=torch.bfloat16, device_map={"": 0})
            cls_name = "AutoModelForCausalLM"
        except Exception as exc:
            log(f"AutoModelForCausalLM fallback ({type(exc).__name__}): {str(exc)[:200]}")
            model = AutoModelForImageTextToText.from_pretrained(str(args.model_dir), dtype=torch.bfloat16, device_map={"": 0})
            cls_name = "AutoModelForImageTextToText"
        model.eval()
        nparam = sum(p.numel() for p in model.parameters())
        log(f"Loaded {cls_name} bfloat16 {nparam/1e9:.3f}B in {time.time()-t0:.1f}s; alloc={torch.cuda.memory_allocated()/2**30:.2f} GiB")

        def gen_batch(prompts_batch: list[str], maxnew: int) -> list[tuple[str, int]]:
            try:
                enc = tok(prompts_batch, return_tensors="pt", padding=True, add_special_tokens=False).to(0)
                with torch.inference_mode():
                    out = model.generate(**enc, max_new_tokens=maxnew, do_sample=False, pad_token_id=tok.pad_token_id)
                res = []
                for j in range(len(prompts_batch)):
                    new = out[j, enc["input_ids"].shape[1]:]
                    n = int((new != tok.pad_token_id).sum())
                    res.append((tok.decode(new, skip_special_tokens=True), n))
                return res
            except torch.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                if len(prompts_batch) == 1:
                    raise
                h = len(prompts_batch) // 2
                log(f"OOM on batch {len(prompts_batch)}, halving -> {h}")
                return gen_batch(prompts_batch[:h], maxnew) + gen_batch(prompts_batch[h:], maxnew)

        # 5. Pre-registered 8 EN + 4 RU probe check (early-collapse guard)
        probe_cards = sorted(cards, key=lambda c: len(json.dumps(c)))[:8]
        p_en_prompts = [render(tok, p4b_cards.messages_b(c, "en"))[0] for c in probe_cards]
        p_ru_prompts = [render(tok, p4b_cards.messages_b(c, "ru"))[0] for c in probe_cards[:4]]
        p_en_outs = gen_batch(p_en_prompts, 200)
        p_ru_outs = gen_batch(p_ru_prompts, 200)

        probe_rows = []
        for c, (txt, nt) in zip(probe_cards, p_en_outs):
            probe_rows.append({"lang": "en", "card_id": c["card_id"], "new_tokens": nt, "has_decision": "DECISION" in txt, "text": txt})
        for c, (txt, nt) in zip(probe_cards[:4], p_ru_outs):
            probe_rows.append({"lang": "ru", "card_id": c["card_id"], "new_tokens": nt, "has_decision": "DECISION" in txt, "text": txt})
        with (raw_dir / "probe_sample.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for r in probe_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        en_good = sum(r["has_decision"] for r in probe_rows if r["lang"] == "en")
        en_mean_tok = sum(r["new_tokens"] for r in probe_rows if r["lang"] == "en") / 8.0
        en_hits = sum(r["new_tokens"] >= 200 for r in probe_rows if r["lang"] == "en")
        ru_good = sum(r["has_decision"] for r in probe_rows if r["lang"] == "ru")
        log(f"Probe results: EN has_DECISION={en_good}/8 mean_tok={en_mean_tok:.1f} hit200={en_hits}/8; RU has_DECISION={ru_good}/4")
        log(f"Probe EN[0]: {probe_rows[0]['text'][:280]!r}")
        log(f"Probe RU[0]: {probe_rows[8]['text'][:280]!r}")

        collapsed = (en_good == 0) and (en_mean_tok < 10.0 or en_hits == 8)
        target_cards = cards[:20] if collapsed else cards
        if collapsed:
            log("EARLY-COLLAPSE RULE TRIGGERED (0/8 DECISION and short/looping outputs). Running 20 EN + 20 RU diagnostic sample.")
        else:
            log("Probe shows structured text generation! Proceeding with full 200 EN + 200 RU = 400 generations.")

        # 6. Run B_en and B_ru identically to P4b run_b.py
        bs = args.batch_size
        all_metas = {}
        for task in ("B_en", "B_ru"):
            lang = task.split("_")[1]
            rend = [render(tok, p4b_cards.messages_b(c, lang)) for c in target_cards]
            prompts = [r[0] for r in rend]
            sysmode = rend[0][1]
            (raw_dir / f"prompt_example_elephant1_{task}.txt").write_text(prompts[min(3, len(prompts) - 1)], encoding="utf-8")
            lens = [len(tok(p, add_special_tokens=False).input_ids) for p in prompts]
            order = sorted(range(len(target_cards)), key=lambda i: lens[i])

            torch.cuda.reset_peak_memory_stats()
            gen_time = 0.0
            done: dict[str, dict[str, Any]] = {}
            for b in range(0, len(order), bs):
                idx = order[b : b + bs]
                torch.cuda.synchronize()
                t1 = time.time()
                outs = gen_batch([prompts[i] for i in idx], 600)
                torch.cuda.synchronize()
                dt_ = time.time() - t1
                gen_time += dt_
                for i, (text, n) in zip(idx, outs):
                    done[target_cards[i]["card_id"]] = {
                        "card_id": target_cards[i]["card_id"],
                        "model": ELEPHANT_REPO,
                        "revision": ELEPHANT_REV,
                        "tag": "elephant1",
                        "task": task,
                        "prompt_tokens": lens[i],
                        "new_tokens": n,
                        "hit_limit": bool(n >= 600),
                        "batch_seconds": round(dt_, 2),
                        "text": text,
                    }
                if (b // bs) % 5 == 0 or b + bs >= len(order):
                    log(f"elephant1 {task}: {min(b + bs, len(order))}/{len(order)} ({dt_:.1f}s)")

            out_path = raw_dir / f"out_elephant1_{task}.jsonl"
            with out_path.open("w", encoding="utf-8", newline="\n") as f:
                for c in target_cards:
                    f.write(json.dumps(done[c["card_id"]], ensure_ascii=False) + "\n")

            meta = {
                "tag": "elephant1",
                "task": task,
                "model": ELEPHANT_REPO,
                "revision": ELEPHANT_REV,
                "cls": cls_name,
                "params": nparam,
                "dtype": "bfloat16",
                "batch": bs,
                "system_mode": sysmode,
                "collapsed_early_stop": collapsed,
                "n_cards": len(target_cards),
                "gen_seconds": round(gen_time, 2),
                "sec_per_card": round(gen_time / max(len(target_cards), 1), 4),
                "new_tokens": sum(r["new_tokens"] for r in done.values()),
                "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                "prompt_tokens_mean": round(sum(lens) / len(lens), 1),
                "prompt_tokens_max": max(lens),
                "hit_limit": sum(r["hit_limit"] for r in done.values()),
                "transformers": transformers.__version__,
                "torch": torch.__version__,
                "gpu": torch.cuda.get_device_name(0),
            }
            (raw_dir / f"meta_elephant1_{task}.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            all_metas[task] = meta
            log(f"DONE {task}: {json.dumps(meta)}")
            log(f"SAMPLE {task}: {done[target_cards[min(3, len(target_cards)-1)]['card_id']]['text'][:280]!r}")

        log("P6_COMPLETE")
    finally:
        log_f.close()


if __name__ == "__main__":
    main()
