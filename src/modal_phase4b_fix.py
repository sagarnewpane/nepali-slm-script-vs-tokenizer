"""
Modal Serverless A100-40GB Pipeline — Phase 4B Fixes & Independent-Review Audit Suite
Designed for a fresh $30 Modal account (auto-creates Volumes, runs jobs in parallel on A100-40GB!).

Stages & Estimated Modal A100-40GB Cost ($2.10/hr):
  1. upload   (~$0.00, 2-5 min)  : Uploads datasets, FIXED_v2 tokenizers & c2/c5/c6 checkpoints to new Modal Volume.
  2. core     (~$5.00, ~75 min)  : 7-point tokenizer audit + Clean Llama c3 (FIXED_v2) + Clean Llama Naive +8k (FIXED_v2)
                                   [in parallel!] + Forced Timing/VRAM + Full NeCCo (~1,295 + rotation + 298 human-rom)
                                   + Frozen-Model Causal Homograph Test.
  3. extended (~$5.20, ~70 min)  : Matched-update Llama c3 (853 steps / 15M fresh words matching c2) +
                                   SmolLM2 15M CPT with MATCHED differential SFT LR (1e-4/2e-5) +
                                   Full-parity Llama rom-std SFT-only [all in parallel!].
  4. seeds    (~$14.50, ~2 hrs)  : Optional 2 extra seeds (1337, 2026) on Llama c2, c3_FIXED_v2, c5 (6 parallel A100s)
                                   for full 3-seed replication (Page 8).
  5. sync     (~$0.00, ~30 sec)  : Downloads all CSVs/JSONs/predictions to local `phase4b_fixes/` and cleanly replaces
                                   ONLY the 40 medium_c3 outputs in `annotation_app/data/blind_items.json`.

Usage (with your new Modal account authenticated via `modal token new` and HF_TOKEN set):
  export HF_TOKEN="hf_..."
  modal run modal_phase4b_fix.py --stage upload
  modal run modal_phase4b_fix.py --stage core
  modal run modal_phase4b_fix.py --stage extended   # optional (~$5.20)
  modal run modal_phase4b_fix.py --stage seeds      # optional (~$14.50)
  modal run modal_phase4b_fix.py --stage sync
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import modal

# ---------------------------------------------------------------------------
# Modal App, Container Image & Auto-Created Volumes (Fresh-Account Safe!)
# ---------------------------------------------------------------------------
APP_NAME = "nepali-slm-phase4b-fixes"
VOL_NAME = "nepali-slm-phase4b"
HF_VOL_NAME = "nepali-slm-hf-cache"
VOL_MOUNT = "/vol"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
hf_cache_vol = modal.Volume.from_name(HF_VOL_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch==2.5.1",
        "transformers>=4.49.0,<5.0.0",
        "tokenizers>=0.21.0",
        "peft>=0.14.0",
        "accelerate>=1.3.0",
        "datasets>=3.2.0",
        "scikit-learn>=1.5.0",
        "indic-transliteration>=2.3.60",
        "pandas>=2.2.0",
        "numpy>=1.26.0",
        "sentencepiece>=0.2.0",
        "protobuf>=5.28.0",
    )
    .env({
        "HF_HOME": "/hf_cache",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
)

LLAMA_ID = "meta-llama/Llama-3.2-3B"
SMOLLM_ID = "HuggingFaceTB/SmolLM2-1.7B"


# ---------------------------------------------------------------------------
# Shared Pure-Python Helpers (Runs Inside Containers)
# ---------------------------------------------------------------------------
def _check_rep_loop(token_ids: List[int], ngram: int = 4, min_repeats: int = 4) -> bool:
    if len(token_ids) < ngram * min_repeats:
        return False
    counts: Dict[Tuple[int, ...], int] = {}
    for i in range(len(token_ids) - ngram + 1):
        g = tuple(token_ids[i : i + ngram])
        counts[g] = counts.get(g, 0) + 1
        if counts[g] >= min_repeats:
            return True
    return False


def _load_fixed_llama_tokenizer(tok_json_path: Path):
    from transformers import PreTrainedTokenizerFast

    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(tok_json_path),
        bos_token="<|begin_of_text|>",
        eos_token="<|end_of_text|>",
        pad_token="<|end_of_text|>",
    )
    assert len(tok) == 136256, f"Expected 136256, got {len(tok)}"
    assert tok.bos_token_id == 128000, f"BOS shifted to {tok.bos_token_id}!"
    assert tok.eos_token_id == 128001, f"EOS shifted to {tok.eos_token_id}!"
    assert tok.pad_token_id == 128001, f"PAD shifted to {tok.pad_token_id}!"
    return tok


def _load_romanizer(vol_root: Path):
    code_dir = str(vol_root / "code")
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    from romanizer import NaturalRomanizer, to_rom_lossless, to_rom_std

    cal_path = vol_root / "code" / "rom_nat_calibration.json"
    nat_model = NaturalRomanizer.load(cal_path) if cal_path.exists() else None

    def convert(text: str, script: str, seed: int = 42) -> str:
        if script == "devanagari":
            return text
        if script == "rom_lossless":
            return to_rom_lossless(text)
        if script == "rom_std":
            return to_rom_std(text)
        if script == "rom_nat":
            return nat_model.convert(text, seed=seed) if nat_model else to_rom_std(text)
        raise ValueError(script)

    return convert, to_rom_std


def _batch_calibrated_macro_f1(cls_preds_log: List[Dict]) -> Tuple[float, float]:
    import numpy as np
    from sklearn.metrics import f1_score

    yt = [r["gold_label"] for r in cls_preds_log]
    k_cls = len(cls_preds_log[0]["label_logliks"])
    means = [float(np.mean([r["label_logliks"][k] for r in cls_preds_log])) for k in range(k_cls)]
    yp_cal = [
        r["all_labels"][int(np.argmax([r["label_logliks"][k] - means[k] for k in range(k_cls)]))]
        for r in cls_preds_log
    ]
    acc = float(np.mean([a == b for a, b in zip(yt, yp_cal)]))
    f1 = float(f1_score(yt, yp_cal, average="macro"))
    return round(acc, 4), round(f1, 4)


# ---------------------------------------------------------------------------
# 1. CPU Job: 7-Point Tokenizer Integrity Audit & Clean CPT Exposure (Page 7)
# ---------------------------------------------------------------------------
@app.function(
    image=image,
    cpu=4.0,
    memory=8192,
    timeout=600,
    volumes={VOL_MOUNT: vol, "/hf_cache": hf_cache_vol},
)
def run_tokenizer_integrity_audit(hf_token: Optional[str] = None) -> Dict:
    import numpy as np
    import pandas as pd
    from tokenizers import Tokenizer as FastRustTokenizer
    from transformers import AutoTokenizer

    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
    vol.reload()
    vol_root = Path(VOL_MOUNT)
    out_dir = vol_root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    base_llama = AutoTokenizer.from_pretrained(LLAMA_ID, use_fast=True, token=hf_token)
    eng_code_tests = [
        "The quick brown fox jumps over the lazy dog in 2026.",
        "def fib(n: int) -> int:\n    return n if n <= 1 else fib(n - 1) + fib(n - 2)",
        "<|begin_of_text|>Hello world!<|end_of_text|>",
        "SELECT id, COUNT(*) FROM annotations WHERE fluency >= 4 GROUP BY id;",
    ]
    nepali_tests = [
        "नेपालका विभिन्न समूह र समुदायबीच एकता छ।",
        "अर्थतन्त्र, कृषि, शिक्षा र स्वास्थ्यमा सुधार आवश्यक छ।",
        "पर्वतारोहणका लागि सगरमाथा विश्वप्रसिद्ध छ।",
    ]

    report: Dict = {}
    for tag, tok_rel in [
        ("llama_c3_repaired_FIXED_v2", "tokenizers/meta-llama__Llama-3.2-3B_ne_repaired_+8000_FIXED_v2.json"),
        ("llama_naive_8k_FIXED_v2", "tokenizers/meta-llama__Llama-3.2-3B_ne_NAIVE_+8000_FIXED_v2.json"),
    ]:
        tok_path = vol_root / tok_rel
        if not tok_path.exists():
            continue
        tok = _load_fixed_llama_tokenizer(tok_path)
        with tempfile.TemporaryDirectory() as tmpd:
            tok.save_pretrained(tmpd)
            reloaded = AutoTokenizer.from_pretrained(tmpd, use_fast=True)

        base_v = base_llama.get_vocab()
        rel_v = reloaded.get_vocab()
        assert len(reloaded) == 136256
        assert len(set(rel_v.values())) == 136256
        assert min(rel_v.values()) == 0 and max(rel_v.values()) == 136255
        assert reloaded.bos_token_id == 128000
        assert reloaded.eos_token_id == 128001
        assert reloaded.pad_token_id == 128001
        for k, bid in base_v.items():
            if 128000 <= bid <= 128255:
                assert rel_v.get(k) == bid, f"Special token drift on {k}: {bid} -> {rel_v.get(k)}"
        for s in eng_code_tests:
            assert base_llama.encode(s, add_special_tokens=False) == reloaded.encode(s, add_special_tokens=False)
        for s in nepali_tests:
            ids = reloaded.encode(s, add_special_tokens=False)
            assert all(not (128000 <= i <= 128255) for i in ids), f"Nepali hit special ID: {ids}"
            assert reloaded.decode(ids, skip_special_tokens=False) == s

        report[tag] = {
            "vocab_size_after_reload": len(reloaded),
            "bos_token_id": reloaded.bos_token_id,
            "eos_token_id": reloaded.eos_token_id,
            "pad_token_id": reloaded.pad_token_id,
            "special_tokens_exact_match_256": True,
            "overlap_special_vs_new_8k": 0,
            "english_code_wrapper_100pct_invariant": True,
            "nepali_roundtrip_100pct_ok": True,
            "samuha_ids": reloaded.encode("समूह", add_special_tokens=False),
        }
        print(f"[PASS 7/7] {tag}: BOS=128000, EOS=128001, 256/256 specials pinned, 0 overlaps!", flush=True)

    # Exact 7.5M CPT exposure for Llama c3_FIXED_v2 -> verify 0 special-token hits!
    t0 = time.time()
    rtok = FastRustTokenizer.from_file(str(vol_root / "tokenizers/meta-llama__Llama-3.2-3B_ne_repaired_+8000_FIXED_v2.json"))
    docs_7p5m, words_so_far = [], 0
    with open(vol_root / "datasets/cpt/cpt_train_ne_devanagari.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            docs_7p5m.append(r["text"])
            words_so_far += r["words"]
            if words_so_far >= 7_500_000:
                break

    counts: Counter = Counter()
    special_hits, total_toks = 0, 0
    for i in range(0, len(docs_7p5m), 1000):
        for enc in rtok.encode_batch(docs_7p5m[i : i + 1000], add_special_tokens=False):
            total_toks += len(enc.ids)
            for tid in enc.ids:
                if 128000 <= tid <= 128255:
                    special_hits += 1
                elif 128256 <= tid <= 136255:
                    counts[tid] += 1
    assert special_hits == 0, f"CRITICAL: {special_hits} special-token hits!"

    added_ids = list(range(128256, 136256))
    arr = np.array([counts.get(tid, 0) for tid in added_ids], dtype=np.int64)
    pd.DataFrame({
        "token_id": added_ids,
        "piece": [rtok.decode([tid], skip_special_tokens=False) for tid in added_ids],
        "cpt_7p5m_hits": arr,
    }).sort_values("cpt_7p5m_hits", ascending=False).to_csv(
        out_dir / "c3_new_token_counts_medium_FIXED_v2.csv", index=False
    )

    report["llama_c3_FIXED_v2_cpt_exposure"] = {
        "n_added_tokens": 8000,
        "special_token_hits_in_cpt": 0,
        "total_ne_cpt_tokens": total_toks,
        "new_tok_share_pct": round(100.0 * float(arr.sum()) / max(total_toks, 1), 2),
        "zero_hits_n": int((arr == 0).sum()),
        "zero_hits_pct": round(100.0 * float((arr == 0).mean()), 2),
        "lt20_hits_pct": round(100.0 * float((arr < 20).mean()), 2),
        "ge100_hits_pct": round(100.0 * float((arr >= 100).mean()), 2),
        "median_hits": int(np.median(arr)),
        "mean_hits": round(float(arr.mean()), 1),
        "elapsed_s": round(time.time() - t0, 1),
    }

    # SmolLM2 & Gemma-3 whole-sequence round-trip checks
    for m_tag, rel_fn, req_sp in [
        ("smollm2_c3", "tokenizers/HuggingFaceTB__SmolLM2-1.7B_ne_repaired_+8000.json", {"<|endoftext|>": 0}),
        ("gemma3_c3", "tokenizers/google__gemma-3-1b-pt_ne_extended_+8000.json", {"<pad>": 0, "<eos>": 1, "<bos>": 2}),
    ]:
        p = vol_root / rel_fn
        if p.exists():
            rt = FastRustTokenizer.from_file(str(p))
            v = rt.get_vocab()
            report[m_tag] = {
                "core_specials_pinned": all(v.get(k) == vid for k, vid in req_sp.items()),
                "whole_seq_nepali_roundtrip_ok": all(
                    rt.decode(rt.encode(s, add_special_tokens=False).ids, skip_special_tokens=False) == s
                    for s in nepali_tests
                ),
                "vocab_entries": len(v),
            }

    (out_dir / "llama_c3_tokenizer_integrity_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    vol.commit()
    hf_cache_vol.commit()
    return report


# ---------------------------------------------------------------------------
# 2. A100-40GB Training + Full Eval Function (Fixed Tokenizer, Auto-Resumable!)
# ---------------------------------------------------------------------------
@app.function(
    image=image,
    gpu="A100-40GB",
    timeout=60 * 60 * 5,
    volumes={VOL_MOUNT: vol, "/hf_cache": hf_cache_vol},
)
def train_and_eval_run(
    run_tag: str,
    model_id: str = LLAMA_ID,
    script: str = "devanagari",
    do_cpt: bool = True,
    cpt_max_words: int = 7_500_000,
    custom_tok_rel: Optional[str] = None,
    fair_max_new_tokens: int = 160,
    seed: int = 42,
    sft_lr: float = 1e-4,
    sft_emb_lr: float = 2e-5,
    hf_token: Optional[str] = None,
) -> Dict:
    """
    Runs one clean CPT -> SFT -> Full Evaluation job on A100-40GB with:
      - Zero-overlap FIXED_v2 tokenizer loading (preserving 128000..128255 special rows untouched!)
      - Exact 111 validation doc ID logging & dev_ref_bytes BPB
      - Belebele (900), raw + Zhou batch-calibrated Cls (498), ARC (400),
        40-prompt gen (p50/p90/p95 + Peak KV), and 30-family Homograph Probe (180).
      - Auto-skips if metrics.json already exists on Volume.
    """
    import gc
    import numpy as np
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, PeftModel, get_peft_model
    from sklearn.metrics import f1_score
    from tokenizers import Tokenizer as FastRustTokenizer
    from torch.utils.data import DataLoader, Dataset
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        PreTrainedTokenizerFast,
        get_cosine_schedule_with_warmup,
    )

    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
    vol.reload()
    vol_root = Path(VOL_MOUNT)
    run_dir = vol_root / "runs" / run_tag
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists():
        print(f"[SKIP - ALREADY DONE] {run_tag}", flush=True)
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    t_job0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.cuda.manual_seed_all(seed)

    # 1. Load Tokenizer (FIXED_v2 safe for Llama, standard Rust load for SmolLM2)
    base_tok = AutoTokenizer.from_pretrained(model_id, use_fast=True, token=hf_token)
    if base_tok.pad_token is None:
        base_tok.pad_token = base_tok.eos_token

    if custom_tok_rel:
        tok_path = vol_root / custom_tok_rel
        assert tok_path.exists(), f"Missing tokenizer on volume: {tok_path}"
        if "Llama" in model_id:
            tok = _load_fixed_llama_tokenizer(tok_path)
        else:
            rtok = FastRustTokenizer.from_file(str(tok_path))
            tok = PreTrainedTokenizerFast(
                tokenizer_object=rtok,
                bos_token=base_tok.bos_token,
                eos_token=base_tok.eos_token,
                unk_token=base_tok.unk_token,
                pad_token=base_tok.pad_token,
            )
    else:
        tok = base_tok

    # 2. Load Base Model + Mean-Init STRICTLY new IDs >= old_v (leaving pretrained special rows untouched!)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
        token=hf_token,
    )
    model.config.use_cache = False
    old_v = model.get_input_embeddings().weight.shape[0]
    new_v = max(len(tok), max(tok.get_vocab().values()) + 1)
    mean_init_stats: Dict = {}

    if custom_tok_rel and new_v > old_v:
        with torch.no_grad():
            old_in = model.get_input_embeddings().weight.detach().clone().float()
            fb_in = old_in.mean(dim=0)
            special_snap = old_in[128000:128256].clone() if "Llama" in model_id else None

        model.resize_token_embeddings(new_v, pad_to_multiple_of=64, mean_resizing=False)
        with torch.no_grad():
            in_w = model.get_input_embeddings().weight
            n_init, n_fb, lens = 0, 0, []
            base_limit = 128000 if "Llama" in model_id else old_v
            for nid in range(old_v, in_w.shape[0]):
                if nid >= new_v:
                    in_w[nid] = fb_in.to(in_w.dtype)
                    n_fb += 1
                    continue
                piece = tok.decode([nid], skip_special_tokens=False)
                bids = [i for i in base_tok.encode(piece, add_special_tokens=False) if 0 <= i < base_limit]
                if bids:
                    in_w[nid] = old_in[bids].mean(dim=0).to(in_w.dtype)
                    n_init += 1
                    lens.append(len(bids))
                else:
                    in_w[nid] = fb_in.to(in_w.dtype)
                    n_fb += 1
            if getattr(model.config, "tie_word_embeddings", True):
                model.tie_weights()
            if special_snap is not None:
                assert torch.allclose(in_w[128000:128256].float(), special_snap.to(in_w.device), atol=1e-2)
            assert int(torch.isnan(in_w).sum().item()) == 0
            mean_init_stats = {
                "old_vocab_size": old_v,
                "new_vocab_size": new_v,
                "padded_emb_rows": int(in_w.shape[0]),
                "n_mean_initialized": n_init,
                "n_fallback_mean": n_fb,
                "avg_constituent_base_tokens": round(float(np.mean(lens)), 2) if lens else 0.0,
                "special_rows_preserved": True,
            }
            print(f"[{run_tag}] Init:", json.dumps(mean_init_stats), flush=True)

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora_cfg = LoraConfig(
        r=32, lora_alpha=64, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        modules_to_save=["embed_tokens", "lm_head"],
        ensure_weight_tying=True,
    )
    model = get_peft_model(model, lora_cfg)
    trainable_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_p = sum(p.numel() for p in model.parameters())

    def eval_val_bpb(max_docs: int = 150) -> Dict:
        dev_recs = [json.loads(l) for l in open(vol_root / "datasets/cpt/cpt_val_ne_devanagari.jsonl", encoding="utf-8")][:max_docs]
        sc_recs = [json.loads(l) for l in open(vol_root / f"datasets/cpt/cpt_val_ne_{script}.jsonl", encoding="utf-8")][:max_docs]
        total_nll, total_toks, dev_bytes, sc_bytes, total_words = 0.0, 0, 0, 0, 0
        used_ids = []
        model.eval()
        with torch.no_grad():
            for dr, sr in zip(dev_recs, sc_recs):
                ids = tok.encode(sr["text"], add_special_tokens=False)
                if len(ids) < 2 or len(ids) > 1024:
                    continue
                used_ids.append(dr.get("id", len(used_ids)))
                inp = torch.tensor([ids], dtype=torch.long, device="cuda")
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(input_ids=inp, labels=inp)
                n_pred = len(ids) - 1
                total_nll += float(out.loss.item()) * n_pred
                total_toks += n_pred
                dev_bytes += len(dr["text"].encode("utf-8"))
                sc_bytes += len(sr["text"].encode("utf-8"))
                total_words += len(dr["text"].split())
        avg_nll = total_nll / max(total_toks, 1)
        bits = total_nll / math.log(2.0)
        return {
            "val_docs": len(used_ids),
            "val_doc_ids": used_ids,
            "val_ref_bytes": dev_bytes,
            "val_nll_per_token": round(avg_nll, 4),
            "val_ppl": round(math.exp(min(avg_nll, 20.0)), 3),
            "val_bpb_script_bytes": round(bits / max(sc_bytes, 1), 4),
            "val_bpb_dev_ref_bytes": round(bits / max(dev_bytes, 1), 4),
            "val_bits_per_word": round(bits / max(total_words, 1), 3),
            "val_tokens": total_toks,
        }

    # 3. Stage A: Continued Pre-Training (CPT)
    pre_cpt_val = eval_val_bpb()
    print(f"[{run_tag}] Pre-CPT Val BPB={pre_cpt_val['val_bpb_dev_ref_bytes']} (PPL={pre_cpt_val['val_ppl']})", flush=True)

    cpt_metrics: Dict = {"skipped": not do_cpt, "pre_cpt_val": pre_cpt_val}
    if do_cpt:
        t_cpt0 = time.time()
        ne_docs, ne_w = [], 0
        with open(vol_root / f"datasets/cpt/cpt_train_ne_{script}.jsonl", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                ne_docs.append(r["text"])
                ne_w += r["words"]
                if cpt_max_words and ne_w >= cpt_max_words:
                    break
        en_docs, en_w = [], 0
        target_en = int(cpt_max_words * (0.10 / 0.90)) if cpt_max_words else None
        with open(vol_root / "datasets/cpt/cpt_train_en_replay.jsonl", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                en_docs.append(r["text"])
                en_w += r["words"]
                if target_en and en_w >= target_en:
                    break
        all_docs = ne_docs + en_docs
        np.random.default_rng(seed).shuffle(all_docs)
        eos_id = tok.eos_token_id
        if "Llama" in model_id:
            assert eos_id == 128001

        flat = []
        for d in all_docs:
            flat.extend(tok.encode(d, add_special_tokens=False))
            flat.append(eos_id)
        chunks = [flat[i : i + 1024] for i in range(0, len(flat) - 1024, 1024)]

        class ChunkDS(Dataset):
            def __len__(self): return len(chunks)
            def __getitem__(self, i):
                x = torch.tensor(chunks[i], dtype=torch.long)
                return {"input_ids": x, "labels": x.clone()}

        cpt_bs = 4 if "3B" in model_id else 8
        cpt_accum = 32 // cpt_bs  # exact effective batch = 32
        dl = DataLoader(ChunkDS(), batch_size=cpt_bs, shuffle=True, drop_last=True, generator=torch.Generator().manual_seed(seed))
        total_steps = len(dl) // cpt_accum
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.01, fused=True)
        sched = get_cosine_schedule_with_warmup(opt, max(5, int(0.05 * total_steps)), total_steps)

        print(f"[{run_tag}] CPT: {ne_w:,} NE + {en_w:,} EN words -> {len(chunks):,} chunks -> {total_steps} steps", flush=True)
        model.train()
        opt.zero_grad(set_to_none=True)
        opt_step, running, loss_log = 0, 0.0, []
        for micro, batch in enumerate(dl, 1):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=batch["input_ids"].cuda(non_blocking=True), labels=batch["labels"].cuda(non_blocking=True))
                loss = out.loss / cpt_accum
            loss.backward()
            running += float(out.loss.item())
            if micro % cpt_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                opt_step += 1
                avg_l = running / cpt_accum
                running = 0.0
                if opt_step == 1 or opt_step % 25 == 0 or opt_step == total_steps:
                    print(f"  [{run_tag} CPT {opt_step:4d}/{total_steps}] loss={avg_l:.4f} ({time.time()-t_cpt0:.0f}s)", flush=True)
                    loss_log.append({"step": opt_step, "loss": round(avg_l, 4)})
        cpt_sec = time.time() - t_cpt0
        post_cpt_val = eval_val_bpb()
        print(f"[{run_tag}] Post-CPT Val BPB={post_cpt_val['val_bpb_dev_ref_bytes']} (PPL={post_cpt_val['val_ppl']})", flush=True)
        cpt_metrics = {
            "skipped": False,
            "cpt_ne_words": ne_w,
            "cpt_en_words": en_w,
            "cpt_chunks": len(chunks),
            "cpt_opt_steps": opt_step,
            "cpt_tokens_seen": opt_step * 32 * 1024,
            "cpt_gpu_seconds": round(cpt_sec, 1),
            "cpt_flops_est": round(6.0 * total_p * (opt_step * 32 * 1024), 1),
            "pre_cpt_val": pre_cpt_val,
            "post_cpt_val": post_cpt_val,
            "loss_curve": loss_log,
        }
        del opt, sched, dl, chunks, flat
        gc.collect()
        torch.cuda.empty_cache()

    # 4. Stage B: SFT (2k native Aya, 3 epochs, differential LR)
    t_sft0 = time.time()
    sft_rows = [json.loads(l) for l in open(vol_root / f"datasets/sft/sft_2k_{script}.jsonl", encoding="utf-8")]
    sft_examples = []
    for r in sft_rows:
        pr = f"### Instruction:\n{r['instruction']}\n\n### Response:\n"
        full = pr + r["response"] + tok.eos_token
        p_ids = tok.encode(pr, add_special_tokens=True)
        f_ids = tok.encode(full, add_special_tokens=True, truncation=True, max_length=1024)
        if len(f_ids) <= len(p_ids) + 2:
            continue
        sft_examples.append((f_ids, [-100] * len(p_ids) + f_ids[len(p_ids):]))

    def sft_collate(batch):
        ml = ((max(len(x[0]) for x in batch) + 7) // 8) * 8
        ii, am, lb = [], [], []
        for ids, lbl in batch:
            pad = ml - len(ids)
            ii.append(ids + [tok.pad_token_id] * pad)
            am.append([1] * len(ids) + [0] * pad)
            lb.append(lbl + [-100] * pad)
        return {"input_ids": torch.tensor(ii), "attention_mask": torch.tensor(am), "labels": torch.tensor(lb)}

    sft_bs = 4 if "3B" in model_id else 8
    sft_accum = 16 // sft_bs
    dl_sft = DataLoader(sft_examples, batch_size=sft_bs, shuffle=True, collate_fn=sft_collate, generator=torch.Generator().manual_seed(seed))
    total_sft = (len(dl_sft) * 3) // sft_accum
    emb_p = [p for n, p in model.named_parameters() if p.requires_grad and ("embed_tokens" in n or "lm_head" in n)]
    lora_p = [p for n, p in model.named_parameters() if p.requires_grad and not ("embed_tokens" in n or "lm_head" in n)]
    opt = torch.optim.AdamW([{"params": lora_p, "lr": sft_lr}, {"params": emb_p, "lr": sft_emb_lr}], weight_decay=0.01, fused=True)
    sched = get_cosine_schedule_with_warmup(opt, max(2, int(0.05 * total_sft)), total_sft)

    model.train()
    opt.zero_grad(set_to_none=True)
    sft_step, sft_micro, sft_toks, sft_run_l, sft_log = 0, 0, 0, 0.0, []
    for _ep in range(3):
        for batch in dl_sft:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(
                    input_ids=batch["input_ids"].cuda(non_blocking=True),
                    attention_mask=batch["attention_mask"].cuda(non_blocking=True),
                    labels=batch["labels"].cuda(non_blocking=True),
                )
                loss = out.loss / sft_accum
            loss.backward()
            sft_run_l += float(out.loss.item())
            sft_toks += int(batch["attention_mask"].sum().item())
            sft_micro += 1
            if sft_micro % sft_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                sft_step += 1
                avg_l = sft_run_l / sft_accum
                sft_run_l = 0.0
                if sft_step == 1 or sft_step % 50 == 0 or sft_step == total_sft:
                    print(f"  [{run_tag} SFT {sft_step:4d}/{total_sft}] loss={avg_l:.4f}", flush=True)
                    sft_log.append({"step": sft_step, "loss": round(avg_l, 4)})
    sft_sec = time.time() - t_sft0
    post_sft_val = eval_val_bpb()
    print(f"[{run_tag}] Post-SFT Val BPB={post_sft_val['val_bpb_dev_ref_bytes']} (PPL={post_sft_val['val_ppl']})", flush=True)

    ckpt_dir = run_dir / "checkpoint"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))
    tok.save_pretrained(str(ckpt_dir))
    if "Llama" in model_id:
        chk_tok = AutoTokenizer.from_pretrained(str(ckpt_dir), use_fast=True)
        assert chk_tok.bos_token_id == 128000 and chk_tok.eos_token_id == 128001, "Saved tokenizer IDs shifted!"
    vol.commit()

    # 5. Stage C: Automated Evals (Belebele 900, raw+batch-cal Cls 498, ARC 400, 40-prompt Gen, Homograph 180)
    model.eval()
    model.config.use_cache = True
    convert, _ = _load_romanizer(vol_root)

    @torch.no_grad()
    def score_choices(prompt: str, choices: List[str]) -> Tuple[int, List[float]]:
        p_ids = tok.encode(prompt, add_special_tokens=True)
        scores = []
        for ch in choices:
            c_ids = tok.encode(" " + ch, add_special_tokens=False)
            if not c_ids:
                scores.append(-1e9)
                continue
            full = torch.tensor([p_ids + c_ids], dtype=torch.long, device="cuda")
            if full.shape[1] > 1536:
                full = full[:, -1536:]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=full).logits
            c_len = len(c_ids)
            shift_logits = logits[0, -c_len - 1 : -1, :].float()
            shift_labels = full[0, -c_len:]
            lps = F.log_softmax(shift_logits, dim=-1).gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
            scores.append(round(float(lps.mean().item()), 5))
        return int(np.argmax(scores)), scores

    bel_items = [json.loads(l) for l in open(vol_root / "datasets/eval/belebele_npi_4scripts.jsonl", encoding="utf-8")]
    bel_ok, bel_log = 0, []
    for it in bel_items:
        sc = it["scripts"][script]
        pred, scores = score_choices(f"Passage: {sc['passage']}\nQuestion: {sc['question']}\nAnswer:", sc["choices"])
        ok = pred == it["answer_idx"]
        bel_ok += int(ok)
        bel_log.append({"id": it["id"], "gold_idx": it["answer_idx"], "pred_idx": pred, "correct": ok, "choice_logliks": scores})
    with open(run_dir / "belebele_predictions.jsonl", "w", encoding="utf-8") as f:
        for r in bel_log:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    cls_items = [json.loads(l) for l in open(vol_root / "datasets/eval/nepali_cls_4scripts.jsonl", encoding="utf-8")]
    yt, yp, cls_log = [], [], []
    for it in cls_items:
        pred, scores = score_choices(f"News: {it['scripts'][script][:800]}\nCategory:", it["all_labels"])
        pl = it["all_labels"][pred]
        yt.append(it["label"]); yp.append(pl)
        cls_log.append({"id": it["id"], "all_labels": it["all_labels"], "gold_label": it["label"], "pred_label": pl, "correct": pl == it["label"], "label_logliks": scores})
    with open(run_dir / "nepali_cls_predictions.jsonl", "w", encoding="utf-8") as f:
        for r in cls_log:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    cal_cls_acc, cal_cls_f1 = _batch_calibrated_macro_f1(cls_log)

    arc_items = [json.loads(l) for l in open(vol_root / "datasets/eval/english_retention_arc400.jsonl", encoding="utf-8")]
    arc_ok, arc_log = 0, []
    for it in arc_items:
        pred, scores = score_choices(f"Question: {it['question']}\nAnswer:", it["choices"])
        ok = pred == it["answer_idx"]
        arc_ok += int(ok)
        arc_log.append({"id": it["id"], "gold_idx": it["answer_idx"], "pred_idx": pred, "correct": ok, "choice_logliks": scores})
    with open(run_dir / "arc_predictions.jsonl", "w", encoding="utf-8") as f:
        for r in arc_log:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 40-prompt fertility-fair generation
    step_g = max(1, len(bel_items) // 40)
    gen_items = bel_items[::step_g][:40]
    cfg_m = model.config
    n_l = getattr(cfg_m, "num_hidden_layers", 28)
    n_kv = getattr(cfg_m, "num_key_value_heads", getattr(cfg_m, "num_attention_heads", 24))
    hd = getattr(cfg_m, "head_dim", getattr(cfg_m, "hidden_size", 3072) // getattr(cfg_m, "num_attention_heads", 24))
    with torch.no_grad():
        w_inp = tok("Warmup", return_tensors="pt", return_token_type_ids=False).to("cuda")
        w_inp.pop("token_type_ids", None)
        _ = model.generate(**w_inp, max_new_tokens=4, do_sample=False, pad_token_id=tok.pad_token_id)

    lats, out_ts, kvs, eos_l, rep_l, gen_recs = [], [], [], [], [], []
    with torch.no_grad():
        for item in gen_items:
            sc = item["scripts"][script]
            gp = f"{sc['passage']}\n\n{sc['question']}"
            prompt = f"### Instruction:\n{gp}\n\n### Response:\n"
            inp = tok(prompt, return_tensors="pt", truncation=True, max_length=768, return_token_type_ids=False).to("cuda")
            inp.pop("token_type_ids", None)
            in_len = inp["input_ids"].shape[1]
            torch.cuda.synchronize(); t0 = time.time()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gout = model.generate(
                    **inp, max_new_tokens=fair_max_new_tokens, do_sample=False,
                    pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, return_dict_in_generate=True,
                )
            torch.cuda.synchronize(); lat = time.time() - t0
            gids = gout.sequences[0][in_len:].tolist()
            n_out = len(gids)
            stopped = (tok.eos_token_id in gids) or (n_out < fair_max_new_tokens)
            looped = _check_rep_loop(gids)
            kv_mb = (2 * n_l * n_kv * hd * (in_len + n_out) * 2) / (1024 * 1024)
            resp = tok.decode(gids, skip_special_tokens=True)
            lats.append(lat); out_ts.append(n_out); kvs.append(kv_mb); eos_l.append(stopped); rep_l.append(looped)
            gen_recs.append({
                "id": item["id"], "prompt": gp, "reference_answer": sc["choices"][item["answer_idx"]],
                "response": resp, "in_tokens": in_len, "out_tokens": n_out,
                "latency_sec": round(lat, 3), "kv_cache_mb": round(kv_mb, 2),
                "eos_stop": stopped, "rep_loop": looped,
            })
    with open(run_dir / "gen_outputs.jsonl", "w", encoding="utf-8") as f:
        for r in gen_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 30-family Homograph Probe (180 items)
    hom_path = vol_root / "datasets/eval/homograph_probe_dataset.jsonl"
    hom_eval = {}
    if hom_path.exists():
        hom_items = [json.loads(l) for l in open(hom_path, encoding="utf-8")]
        hb = defaultdict(list)
        hlog = []
        for i, it in enumerate(hom_items):
            p_s = convert(it["prompt_dev"], script, seed=42 + i)
            ch_s = [convert(c, script, seed=1000 + i * 2 + j) for j, c in enumerate(it["choices_dev"])]
            pred, scores = score_choices(p_s, ch_s)
            ok = int(pred == it["gold_idx"])
            hb[(it["family_type"], it["context_type"])].append(ok)
            hlog.append({
                "label": run_tag, "probe_id": it["probe_id"], "family_id": it["family_id"],
                "family_type": it["family_type"], "context_type": it["context_type"],
                "gold_idx": it["gold_idx"], "pred_idx": pred, "correct": ok, "scores": scores,
            })
        with open(run_dir / "homograph_predictions.jsonl", "w", encoding="utf-8") as f:
            for r in hlog:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        hom_eval = {
            "homograph_coll_weak": round(float(np.mean(hb[("collision", "weak")])), 4),
            "homograph_coll_strong": round(float(np.mean(hb[("collision", "strong")])), 4),
            "homograph_ctrl_weak": round(float(np.mean(hb[("control", "weak")])), 4),
            "homograph_ctrl_strong": round(float(np.mean(hb[("control", "strong")])), 4),
        }

    lats_a = np.array(lats, dtype=float)
    total_sec = round(time.time() - t_job0, 1)
    summary = {
        "run_tag": run_tag,
        "model_id": model_id,
        "script": script,
        "seed": seed,
        "gpu": torch.cuda.get_device_name(0),
        "precision": "bf16_lora",
        "trainable_params": trainable_p,
        "total_params": total_p,
        "tokenizer_rel": custom_tok_rel or "base",
        "bos_eos_ids": [tok.bos_token_id, tok.eos_token_id],
        "mean_init_stats": mean_init_stats,
        "cpt": cpt_metrics,
        "sft": {
            "sft_scale": "2k", "sft_examples": len(sft_examples), "sft_lr": sft_lr, "sft_emb_lr": sft_emb_lr,
            "sft_opt_steps": sft_step, "sft_tokens_seen": sft_toks, "sft_gpu_seconds": round(sft_sec, 1),
            "loss_curve": sft_log, "post_sft_val": post_sft_val,
        },
        "eval": {
            "belebele_acc": round(bel_ok / len(bel_items), 4),
            "nepali_cls_raw_acc": round(float(np.mean([a == b for a, b in zip(yt, yp)])), 4),
            "nepali_cls_raw_macro_f1": round(float(f1_score(yt, yp, average="macro")), 4),
            "nepali_cls_batch_cal_acc": cal_cls_acc,
            "nepali_cls_batch_cal_macro_f1": cal_cls_f1,
            "english_arc_acc": round(arc_ok / len(arc_items), 4),
            **hom_eval,
        },
        "efficiency": {
            "fair_max_new_tokens": fair_max_new_tokens,
            "mean_out_tokens": round(float(np.mean(out_ts)), 1),
            "mean_lat_s": round(float(lats_a.mean()), 3),
            "p50_lat_s": round(float(np.percentile(lats_a, 50)), 3),
            "p90_lat_s": round(float(np.percentile(lats_a, 90)), 3),
            "p95_lat_s": round(float(np.percentile(lats_a, 95)), 3),
            "mean_kv_mb": round(float(np.mean(kvs)), 2),
            "peak_kv_mb": round(float(np.max(kvs)), 2),
            "eos_stop_rate": round(float(np.mean(eos_l)), 4),
            "truncation_rate": round(float(np.mean([(o >= fair_max_new_tokens) or (not e) for o, e in zip(out_ts, eos_l)])), 4),
            "rep_loop_rate": round(float(np.mean(rep_l)), 4),
        },
        "total_job_seconds": total_sec,
        "est_modal_cost_usd_a100_40gb": round((total_sec / 3600.0) * 2.10, 3),
    }
    metrics_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    out_dir = vol_root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{run_tag}_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    vol.commit()
    hf_cache_vol.commit()
    print(f"\nDONE {run_tag} in {total_sec}s (~${summary['est_modal_cost_usd_a100_40gb']:.2f})", flush=True)
    return summary


# ---------------------------------------------------------------------------
# 3. A100-40GB Inference Audits (Page 3 Timing/VRAM + Page 5-6 Full NeCCo + Page 4 Causal Homograph)
# ---------------------------------------------------------------------------
@app.function(
    image=image,
    gpu="A100-40GB",
    timeout=60 * 60 * 2,
    volumes={VOL_MOUNT: vol, "/hf_cache": hf_cache_vol},
)
def run_inference_review_audits(hf_token: Optional[str] = None) -> Dict:
    import gc
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
    vol.reload()
    vol_root = Path(VOL_MOUNT)
    out_dir = vol_root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    convert, to_rom_std = _load_romanizer(vol_root)

    def load_merged(ckpt_dir: Optional[Path], tok_override: Optional[Path] = None):
        gc.collect(); torch.cuda.empty_cache()
        if tok_override is not None and tok_override.exists():
            tok = _load_fixed_llama_tokenizer(tok_override)
        elif ckpt_dir is not None and (ckpt_dir / "tokenizer.json").exists():
            tok = AutoTokenizer.from_pretrained(str(ckpt_dir), use_fast=True)
        else:
            tok = AutoTokenizer.from_pretrained(LLAMA_ID, use_fast=True, token=hf_token)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        base = AutoModelForCausalLM.from_pretrained(
            LLAMA_ID, dtype=torch.bfloat16, low_cpu_mem_usage=True, attn_implementation="sdpa", token=hf_token
        )
        old_v = base.get_input_embeddings().weight.shape[0]
        new_v = max(len(tok), max(tok.get_vocab().values()) + 1)
        if new_v > old_v:
            base.resize_token_embeddings(new_v, pad_to_multiple_of=64, mean_resizing=False)
        base = base.to(device="cuda", dtype=torch.bfloat16)
        if ckpt_dir is not None:
            peft_m = PeftModel.from_pretrained(base, str(ckpt_dir), low_cpu_mem_usage=True)
            model = peft_m.merge_and_unload()
            del peft_m, base
            gc.collect(); torch.cuda.empty_cache()
        else:
            model = base
        model.eval(); model.config.use_cache = True
        return model, tok

    @torch.no_grad()
    def score_choices(model, tok, prompt: str, choices: List[str]) -> Tuple[int, List[float]]:
        p_ids = tok.encode(prompt, add_special_tokens=True)
        scores = []
        for ch in choices:
            c_ids = tok.encode(" " + ch, add_special_tokens=False)
            if not c_ids:
                scores.append(-1e9)
                continue
            full = torch.tensor([p_ids + c_ids], dtype=torch.long, device="cuda")
            if full.shape[1] > 1536:
                full = full[:, -1536:]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=full).logits
            c_len = len(c_ids)
            lps = F.log_softmax(logits[0, -c_len - 1 : -1, :].float(), dim=-1).gather(
                -1, full[0, -c_len:].unsqueeze(-1)
            ).squeeze(-1)
            scores.append(round(float(lps.mean().item()), 5))
        return int(np.argmax(scores)), scores

    # Locate available Llama checkpoints on Volume (newly trained + uploaded c2/c5/c6)
    c3_fixed_ckpt = vol_root / "runs/medium_c3_dev_repaired_8k_FIXED_v2_7p5Mw_sft2k_seed42/checkpoint"
    naive_fixed_ckpt = vol_root / "runs/medium_ablation_naive_8k_FIXED_v2_7p5Mw_sft2k_seed42/checkpoint"
    c2_ckpt = vol_root / "uploaded_ckpts/medium_c2_dev_orig_cpt_sft_7p5Mw_sft2k_seed42"
    c5_ckpt = vol_root / "uploaded_ckpts/medium_c5_rom_std_cpt_sft_7p5Mw_sft2k_seed42"
    c6_ckpt = vol_root / "uploaded_ckpts/medium_c6_rom_nat_cpt_sft_7p5Mw_sft2k_seed42"

    c3_tok_p = vol_root / "tokenizers/meta-llama__Llama-3.2-3B_ne_repaired_+8000_FIXED_v2.json"
    naive_tok_p = vol_root / "tokenizers/meta-llama__Llama-3.2-3B_ne_NAIVE_+8000_FIXED_v2.json"

    # ---- A. Clone NeCCo & parse ALL published Devanagari domains (~1,295 items) + 298 human Romanized ----
    necco_dir = Path("/tmp/NeCCo")
    if not necco_dir.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/Mezamenta-Nakama09/NeCCo", str(necco_dir)], check=True)

    all_dev_necco, seen_q, human_rom_necco = [], set(), []
    for p in sorted(necco_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in {".csv", ".json", ".jsonl"} or ".git" in str(p):
            continue
        try:
            if p.suffix.lower() == ".csv":
                rows = pd.read_csv(p).to_dict(orient="records")
            elif p.suffix.lower() == ".jsonl":
                rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
            else:
                obj = json.loads(p.read_text(encoding="utf-8"))
                rows = obj if isinstance(obj, list) else next((v for v in obj.values() if isinstance(v, list) and v and isinstance(v[0], dict)), [])
        except Exception:
            continue
        if not rows or not isinstance(rows[0], dict):
            continue
        kl = {k.lower(): k for k in rows[0].keys()}
        qk = next((kl[k] for k in kl if "question" in k or k in {"q", "prompt"}), None)
        ak = next((kl[k] for k in kl if "answer" in k or "correct" in k or "label" in k), None)
        ok_list = next((kl[k] for k in kl if "option" in k or "choice" in k), None)
        if not (qk and ak):
            continue
        parsed = []
        for idx, r in enumerate(rows):
            q = str(r.get(qk, "")).strip()
            if not q:
                continue
            if ok_list and isinstance(r.get(ok_list), list):
                ch = [str(c).strip() for c in r[ok_list]]
            elif ok_list and isinstance(r.get(ok_list), dict):
                ch = [str(r[ok_list][k]).strip() for k in sorted(r[ok_list].keys())]
            else:
                ch = []
                for lt in ["a", "b", "c", "d"]:
                    ck = next((kl[k] for k in kl if k in {lt, f"option_{lt}", f"opt_{lt}", f"choice_{lt}", f"option {lt}"}), None)
                    if ck and pd.notna(r.get(ck)):
                        ch.append(str(r[ck]).strip())
            if len(ch) < 2:
                continue
            ra = r.get(ak)
            if isinstance(ra, int) and 0 <= ra < len(ch):
                gi = ra
            elif str(ra).strip().upper() in {"A", "B", "C", "D"}:
                gi = "ABCD".index(str(ra).strip().upper())
            elif str(ra).strip() in ch:
                gi = ch.index(str(ra).strip())
            elif str(ra).strip().isdigit() and int(str(ra).strip()) in range(1, len(ch) + 1):
                gi = int(str(ra).strip()) - 1
            else:
                continue
            parsed.append({"id": f"{p.stem}_{idx:04d}", "file": p.name, "question": q, "choices": ch, "gold_idx": gi})
        if len(parsed) < 20:
            continue
        dev_share = float(np.mean([bool(re.search(r"[\u0900-\u097F]", x["question"])) for x in parsed]))
        if dev_share > 0.5:
            for it in parsed:
                if it["question"] not in seen_q:
                    seen_q.add(it["question"])
                    all_dev_necco.append(it)
        elif dev_share < 0.1 and ("roman" in p.name.lower() or "rom" in p.name.lower()):
            if len(parsed) > len(human_rom_necco):
                human_rom_necco = parsed

    print(f"[NeCCo] All Devanagari domains={len(all_dev_necco)} | Human-Romanized={len(human_rom_necco)}", flush=True)

    # ---- B. Load Belebele sample20 (Forced Timing) + Strong Homograph items (Frozen Causal) ----
    bel_all = [json.loads(l) for l in open(vol_root / "datasets/eval/belebele_npi_4scripts.jsonl", encoding="utf-8")]
    sample20 = bel_all[:: max(1, len(bel_all) // 20)][:20]
    hom_strong = [
        json.loads(l)
        for l in open(vol_root / "datasets/eval/homograph_probe_dataset.jsonl", encoding="utf-8")
        if json.loads(l)["context_type"] == "strong"
    ]

    timing_rows, necco_rows, causal_rows, causal_preds = [], [], [], []
    audit_models = [
        ("c0_base",             None,             "devanagari", None,        False, False, True),
        ("c2_dev_orig",         c2_ckpt,          "devanagari", None,        True,  True,  True),
        ("c3_repaired_FIXED",   c3_fixed_ckpt,    "devanagari", c3_tok_p,    True,  True,  True),
        ("naive_8k_FIXED",      naive_fixed_ckpt, "devanagari", naive_tok_p, True,  True,  False),
        ("c5_rom_std",          c5_ckpt,          "rom_std",    None,        True,  True,  False),
        ("c6_rom_nat",          c6_ckpt,          "rom_nat",    None,        False, True,  False),
    ]

    for label, ckpt, sc, tok_ov, do_timing, do_necco, do_causal in audit_models:
        if ckpt is not None and not (ckpt / "adapter_model.safetensors").exists():
            print(f"[SKIP] Missing checkpoint for {label}: {ckpt}", flush=True)
            continue
        t0 = time.time()
        model, tok = load_merged(ckpt, tok_override=tok_ov)

        # 1. Forced Identical-Answer Timing, TTFT, Actual KV Bytes & Clean Peak VRAM (Page 3)
        if do_timing:
            with torch.no_grad():
                w_inp = tok("Warmup", return_tensors="pt", return_token_type_ids=False).to("cuda")
                w_inp.pop("token_type_ids", None)
                _ = model.generate(**w_inp, max_new_tokens=4, do_sample=False, pad_token_id=tok.pad_token_id)
            ttfts, tots, decs, in_ts, out_ts, actual_kvs, pvrams = [], [], [], [], [], [], []
            with torch.no_grad():
                for item in sample20:
                    s = item["scripts"][sc]
                    prompt = f"### Instruction:\n{s['passage']}\n\n{s['question']}\n\n### Response:\n"
                    g_len = max(4, len(tok.encode(s["choices"][item["answer_idx"]], add_special_tokens=False)))
                    inp = tok(prompt, return_tensors="pt", truncation=True, max_length=768, return_token_type_ids=False).to("cuda")
                    inp.pop("token_type_ids", None)
                    in_len = inp["input_ids"].shape[1]

                    torch.cuda.synchronize(); t1 = time.time()
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        _ = model.generate(**inp, min_new_tokens=1, max_new_tokens=1, do_sample=False, pad_token_id=tok.pad_token_id)
                    torch.cuda.synchronize(); ttft = time.time() - t1

                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize(); t2 = time.time()
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        gout = model.generate(
                            **inp, min_new_tokens=g_len, max_new_tokens=g_len, do_sample=False,
                            pad_token_id=tok.pad_token_id, return_dict_in_generate=True, use_cache=True,
                        )
                    torch.cuda.synchronize(); tot = time.time() - t2

                    kv_bytes = 0
                    pkv = gout.past_key_values
                    if pkv is not None:
                        if hasattr(pkv, "key_cache"):
                            for kt, vt in zip(pkv.key_cache, pkv.value_cache):
                                kv_bytes += kt.numel() * kt.element_size() + vt.numel() * vt.element_size()
                        else:
                            for lkv in pkv:
                                for ten in lkv:
                                    if torch.is_tensor(ten):
                                        kv_bytes += ten.numel() * ten.element_size()
                    ttfts.append(ttft); tots.append(tot); decs.append(max(0.0, tot - ttft))
                    in_ts.append(in_len); out_ts.append(g_len)
                    actual_kvs.append(kv_bytes / (1024 * 1024))
                    pvrams.append(torch.cuda.max_memory_allocated() / (1024 * 1024))
            trow = {
                "label": label, "script": sc, "gpu": torch.cuda.get_device_name(0), "n_prompts": len(sample20),
                "mean_in_tok": round(float(np.mean(in_ts)), 1), "mean_forced_gold_tok": round(float(np.mean(out_ts)), 1),
                "p50_ttft_ms": round(1000.0 * float(np.percentile(ttfts, 50)), 2),
                "p95_ttft_ms": round(1000.0 * float(np.percentile(ttfts, 95)), 2),
                "p50_total_ms": round(1000.0 * float(np.percentile(tots, 50)), 2),
                "p95_total_ms": round(1000.0 * float(np.percentile(tots, 95)), 2),
                "mean_decode_ms": round(1000.0 * float(np.mean(decs)), 2),
                "mean_actual_kv_mb": round(float(np.mean(actual_kvs)), 2),
                "peak_actual_kv_mb": round(float(np.max(actual_kvs)), 2),
                "clean_inference_peak_vram_mb": round(float(np.max(pvrams)), 1),
            }
            timing_rows.append(trow)
            print("  [Forced+VRAM]", json.dumps(trow), flush=True)

        # 2. Full NeCCo All Domains (~1,295) + Rotated A/B/C/D + 298 Human-Typed Romanized Logs (Pages 5-6)
        if do_necco and all_dev_necco:
            orig_ok, rot_ok, preds_full = 0, 0, []
            for i, it in enumerate(all_dev_necco):
                q_s = convert(it["question"], sc, seed=2026 + i)
                ch_s = [convert(c, sc, seed=5000 + i * 4 + j) for j, c in enumerate(it["choices"])]
                p_o, _ = score_choices(model, tok, f"Question: {q_s}\nAnswer:", ch_s)
                ok_o = int(p_o == it["gold_idx"]); orig_ok += ok_o
                k = len(ch_s); shift = i % k
                ch_rot = ch_s[shift:] + ch_s[:shift]
                gold_rot = (it["gold_idx"] - shift) % k
                letters = ["A", "B", "C", "D"][:k]
                pr_let = f"Question: {q_s}\n" + "\n".join(f"{lt}. {ct}" for lt, ct in zip(letters, ch_rot)) + "\nAnswer:"
                p_l, _ = score_choices(model, tok, pr_let, letters)
                ok_r = int(p_l == gold_rot); rot_ok += ok_r
                preds_full.append({
                    "id": it["id"], "file": it["file"], "gold_idx": it["gold_idx"],
                    "pred_text_idx": p_o, "correct_text": ok_o,
                    "gold_rot_idx": gold_rot, "pred_letter_rot_idx": p_l, "correct_letter_rot": ok_r,
                })
            with open(out_dir / f"necco_full_{label}_preds.jsonl", "w", encoding="utf-8") as f:
                for r in preds_full:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

            hrom_acc = None
            if human_rom_necco and label in {"c5_rom_std", "c6_rom_nat"}:
                hok, hlog = 0, []
                for it in human_rom_necco:
                    p_h, sc_h = score_choices(model, tok, f"Question: {it['question']}\nAnswer:", it["choices"])
                    ok_h = int(p_h == it["gold_idx"]); hok += ok_h
                    hlog.append({"id": it["id"], "gold_idx": it["gold_idx"], "pred_idx": p_h, "correct": ok_h, "scores": sc_h})
                hrom_acc = round(hok / len(human_rom_necco), 4)
                with open(out_dir / f"necco_human_rom298_{label}_preds.jsonl", "w", encoding="utf-8") as f:
                    for r in hlog:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")

            nrow = {
                "label": label, "script": sc, "n_all_domains": len(all_dev_necco),
                "necco_text_acc": round(orig_ok / len(all_dev_necco), 4),
                "necco_rotated_letter_acc": round(rot_ok / len(all_dev_necco), 4),
                "necco_human_rom298_acc": hrom_acc,
            }
            necco_rows.append(nrow)
            print("  [Full NeCCo]", json.dumps(nrow), flush=True)

        # 3. Frozen-Model Target-Only Causal Cue Removal + Masked Context Control (Page 4)
        if do_causal:
            rmap = defaultdict(list)
            for it in hom_strong:
                w_dev = it["target_word_dev"]
                w_std = to_rom_std(w_dev)
                p_dev = it["prompt_dev"]
                ch_fixed = it["choices_dev"]
                for mode, pr in [
                    ("native_cue", p_dev),
                    ("target_only_rom_std", p_dev.replace(w_dev, w_std)),
                    ("masked_context_only", p_dev.replace(w_dev, "____")),
                ]:
                    pred, _ = score_choices(model, tok, pr, ch_fixed)
                    ok = int(pred == it["gold_idx"])
                    rmap[(mode, it["family_type"])].append((it["family_id"], ok))
                    causal_preds.append({
                        "label": label, "mode": mode, "probe_id": it["probe_id"],
                        "family_id": it["family_id"], "family_type": it["family_type"],
                        "gold_idx": it["gold_idx"], "pred_idx": pred, "correct": ok,
                    })

            def _fam_drops(ft):
                a_f, b_f = defaultdict(list), defaultdict(list)
                for fid, ok in rmap[("native_cue", ft)]: a_f[fid].append(ok)
                for fid, ok in rmap[("target_only_rom_std", ft)]: b_f[fid].append(ok)
                return [float(np.mean(a_f[k]) - np.mean(b_f[k])) for k in sorted(a_f)]

            dc, dk = _fam_drops("collision"), _fam_drops("control")
            rng = np.random.default_rng(2026)
            boots = sorted(
                float(np.mean(rng.choice(dc, len(dc), replace=True)) - np.mean(rng.choice(dk, len(dk), replace=True)))
                for _ in range(10000)
            )
            crow = {
                "label": label,
                "coll_native_cue": round(float(np.mean([ok for _, ok in rmap[("native_cue", "collision")]])), 4),
                "coll_target_rom_std": round(float(np.mean([ok for _, ok in rmap[("target_only_rom_std", "collision")]])), 4),
                "coll_masked_only": round(float(np.mean([ok for _, ok in rmap[("masked_context_only", "collision")]])), 4),
                "ctrl_native_cue": round(float(np.mean([ok for _, ok in rmap[("native_cue", "control")]])), 4),
                "ctrl_target_rom_std": round(float(np.mean([ok for _, ok in rmap[("target_only_rom_std", "control")]])), 4),
                "ctrl_masked_only": round(float(np.mean([ok for _, ok in rmap[("masked_context_only", "control")]])), 4),
                "coll_drop": round(float(np.mean(dc)), 4),
                "ctrl_drop": round(float(np.mean(dk)), 4),
                "did_extra_collision_drop": round(float(np.mean(dc) - np.mean(dk)), 4),
                "did_ci95_lo": round(boots[250], 4),
                "did_ci95_hi": round(boots[9750], 4),
            }
            causal_rows.append(crow)
            print("  [Frozen Causal]", json.dumps(crow), flush=True)

        del model; gc.collect(); torch.cuda.empty_cache()
        print(f"Finished {label} in {time.time()-t0:.1f}s", flush=True)

    pd.DataFrame(timing_rows).to_csv(out_dir / "forced_timing_and_vram_audit.csv", index=False)
    pd.DataFrame(necco_rows).to_csv(out_dir / "necco_full_all_domains_summary.csv", index=False)
    pd.DataFrame(causal_rows).to_csv(out_dir / "frozen_causal_homograph_audit.csv", index=False)
    with open(out_dir / "frozen_causal_homograph_preds.jsonl", "w", encoding="utf-8") as f:
        for r in causal_preds:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    vol.commit()
    return {"timing": timing_rows, "necco": necco_rows, "causal": causal_rows}


# ---------------------------------------------------------------------------
# 3b. Fast Resume-Eval-Only From Already-Trained Checkpoint (No Retraining!)
# ---------------------------------------------------------------------------
@app.function(
    image=image,
    gpu="A100-40GB",
    timeout=60 * 60,
    volumes={VOL_MOUNT: vol, "/hf_cache": hf_cache_vol},
)
def resume_eval_from_checkpoint(
    run_tag: str,
    model_id: str = LLAMA_ID,
    script: str = "devanagari",
    custom_tok_rel: Optional[str] = None,
    fair_max_new_tokens: int = 160,
    seed: int = 42,
    train_meta: Optional[Dict] = None,
    hf_token: Optional[str] = None,
) -> Dict:
    """Finishes Stage C evals (reusing saved Belebele/Cls/ARC predictions if complete,
    running 40-prompt gen + 180-item Homograph + post-SFT Val BPB) from a saved checkpoint."""
    import gc
    import numpy as np
    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from sklearn.metrics import f1_score
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
    vol.reload()
    vol_root = Path(VOL_MOUNT)
    run_dir = vol_root / "runs" / run_tag
    ckpt_dir = run_dir / "checkpoint"
    assert (ckpt_dir / "adapter_model.safetensors").exists(), f"Missing saved checkpoint: {ckpt_dir}"

    t0_job = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if custom_tok_rel and "Llama" in model_id:
        tok = _load_fixed_llama_tokenizer(vol_root / custom_tok_rel)
    else:
        tok = AutoTokenizer.from_pretrained(str(ckpt_dir), use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if "Llama" in model_id:
        assert tok.bos_token_id == 128000 and tok.eos_token_id == 128001

    base = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, low_cpu_mem_usage=True, attn_implementation="sdpa", token=hf_token
    )
    old_v = base.get_input_embeddings().weight.shape[0]
    new_v = max(len(tok), max(tok.get_vocab().values()) + 1)
    if new_v > old_v:
        base.resize_token_embeddings(new_v, pad_to_multiple_of=64, mean_resizing=False)
    base = base.to(device="cuda", dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(base, str(ckpt_dir), low_cpu_mem_usage=True)
    model.eval()
    model.config.use_cache = True
    convert, _ = _load_romanizer(vol_root)

    # Recompute exact Post-SFT Val BPB (including val_doc_ids)
    dev_recs = [json.loads(l) for l in open(vol_root / "datasets/cpt/cpt_val_ne_devanagari.jsonl", encoding="utf-8")][:150]
    sc_recs = [json.loads(l) for l in open(vol_root / f"datasets/cpt/cpt_val_ne_{script}.jsonl", encoding="utf-8")][:150]
    total_nll, total_toks, dev_bytes, sc_bytes, total_words, used_ids = 0.0, 0, 0, 0, 0, []
    with torch.no_grad():
        for dr, sr in zip(dev_recs, sc_recs):
            ids = tok.encode(sr["text"], add_special_tokens=False)
            if len(ids) < 2 or len(ids) > 1024:
                continue
            used_ids.append(dr.get("id", len(used_ids)))
            inp = torch.tensor([ids], dtype=torch.long, device="cuda")
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=inp, labels=inp)
            n_pred = len(ids) - 1
            total_nll += float(out.loss.item()) * n_pred
            total_toks += n_pred
            dev_bytes += len(dr["text"].encode("utf-8"))
            sc_bytes += len(sr["text"].encode("utf-8"))
            total_words += len(dr["text"].split())
    avg_nll = total_nll / max(total_toks, 1)
    bits = total_nll / math.log(2.0)
    post_sft_val = {
        "val_docs": len(used_ids),
        "val_doc_ids": used_ids,
        "val_ref_bytes": dev_bytes,
        "val_nll_per_token": round(avg_nll, 4),
        "val_ppl": round(math.exp(min(avg_nll, 20.0)), 3),
        "val_bpb_script_bytes": round(bits / max(sc_bytes, 1), 4),
        "val_bpb_dev_ref_bytes": round(bits / max(dev_bytes, 1), 4),
        "val_bits_per_word": round(bits / max(total_words, 1), 3),
        "val_tokens": total_toks,
    }
    print(f"[{run_tag}] Verified Post-SFT Val BPB={post_sft_val['val_bpb_dev_ref_bytes']} (PPL={post_sft_val['val_ppl']})", flush=True)

    @torch.no_grad()
    def score_choices(prompt: str, choices: List[str]) -> Tuple[int, List[float]]:
        p_ids = tok.encode(prompt, add_special_tokens=True)
        scores = []
        for ch in choices:
            c_ids = tok.encode(" " + ch, add_special_tokens=False)
            if not c_ids:
                scores.append(-1e9)
                continue
            full = torch.tensor([p_ids + c_ids], dtype=torch.long, device="cuda")
            if full.shape[1] > 1536:
                full = full[:, -1536:]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=full).logits
            c_len = len(c_ids)
            lps = F.log_softmax(logits[0, -c_len - 1 : -1, :].float(), dim=-1).gather(
                -1, full[0, -c_len:].unsqueeze(-1)
            ).squeeze(-1)
            scores.append(round(float(lps.mean().item()), 5))
        return int(np.argmax(scores)), scores

    # Load or run Belebele (900)
    bel_items = [json.loads(l) for l in open(vol_root / "datasets/eval/belebele_npi_4scripts.jsonl", encoding="utf-8")]
    bel_p = run_dir / "belebele_predictions.jsonl"
    if bel_p.exists() and sum(1 for l in open(bel_p, encoding="utf-8") if l.strip()) == len(bel_items):
        bel_log = [json.loads(l) for l in open(bel_p, encoding="utf-8") if l.strip()]
        bel_ok = sum(int(bool(r["correct"])) for r in bel_log)
        print(f"[{run_tag}] Reused saved Belebele ({bel_ok}/{len(bel_items)})", flush=True)
    else:
        bel_ok, bel_log = 0, []
        for it in bel_items:
            sc = it["scripts"][script]
            pred, scores = score_choices(f"Passage: {sc['passage']}\nQuestion: {sc['question']}\nAnswer:", sc["choices"])
            ok = pred == it["answer_idx"]
            bel_ok += int(ok)
            bel_log.append({"id": it["id"], "gold_idx": it["answer_idx"], "pred_idx": pred, "correct": ok, "choice_logliks": scores})
        with open(bel_p, "w", encoding="utf-8") as f:
            for r in bel_log:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Load or run Nepali Cls (498)
    cls_items = [json.loads(l) for l in open(vol_root / "datasets/eval/nepali_cls_4scripts.jsonl", encoding="utf-8")]
    cls_p = run_dir / "nepali_cls_predictions.jsonl"
    if cls_p.exists() and sum(1 for l in open(cls_p, encoding="utf-8") if l.strip()) == len(cls_items):
        cls_log = [json.loads(l) for l in open(cls_p, encoding="utf-8") if l.strip()]
        yt = [r["gold_label"] for r in cls_log]
        yp = [r["pred_label"] for r in cls_log]
        print(f"[{run_tag}] Reused saved NepaliCls ({len(cls_log)} rows)", flush=True)
    else:
        yt, yp, cls_log = [], [], []
        for it in cls_items:
            pred, scores = score_choices(f"News: {it['scripts'][script][:800]}\nCategory:", it["all_labels"])
            pl = it["all_labels"][pred]
            yt.append(it["label"]); yp.append(pl)
            cls_log.append({"id": it["id"], "all_labels": it["all_labels"], "gold_label": it["label"], "pred_label": pl, "correct": pl == it["label"], "label_logliks": scores})
        with open(cls_p, "w", encoding="utf-8") as f:
            for r in cls_log:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    cal_cls_acc, cal_cls_f1 = _batch_calibrated_macro_f1(cls_log)

    # Load or run English ARC (400)
    arc_items = [json.loads(l) for l in open(vol_root / "datasets/eval/english_retention_arc400.jsonl", encoding="utf-8")]
    arc_p = run_dir / "arc_predictions.jsonl"
    if arc_p.exists() and sum(1 for l in open(arc_p, encoding="utf-8") if l.strip()) == len(arc_items):
        arc_log = [json.loads(l) for l in open(arc_p, encoding="utf-8") if l.strip()]
        arc_ok = sum(int(bool(r["correct"])) for r in arc_log)
        print(f"[{run_tag}] Reused saved ARC ({arc_ok}/{len(arc_items)})", flush=True)
    else:
        arc_ok, arc_log = 0, []
        for it in arc_items:
            pred, scores = score_choices(f"Question: {it['question']}\nAnswer:", it["choices"])
            ok = pred == it["answer_idx"]
            arc_ok += int(ok)
            arc_log.append({"id": it["id"], "gold_idx": it["answer_idx"], "pred_idx": pred, "correct": ok, "choice_logliks": scores})
        with open(arc_p, "w", encoding="utf-8") as f:
            for r in arc_log:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 40-prompt fertility-fair generation (with token_type_ids cleanly stripped!)
    step_g = max(1, len(bel_items) // 40)
    gen_items = bel_items[::step_g][:40]
    cfg_m = model.config
    n_l = getattr(cfg_m, "num_hidden_layers", 28)
    n_kv = getattr(cfg_m, "num_key_value_heads", getattr(cfg_m, "num_attention_heads", 24))
    hd = getattr(cfg_m, "head_dim", getattr(cfg_m, "hidden_size", 3072) // getattr(cfg_m, "num_attention_heads", 24))
    with torch.no_grad():
        w_inp = tok("Warmup", return_tensors="pt", return_token_type_ids=False).to("cuda")
        w_inp.pop("token_type_ids", None)
        _ = model.generate(**w_inp, max_new_tokens=4, do_sample=False, pad_token_id=tok.pad_token_id)

    lats, out_ts, kvs, eos_l, rep_l, gen_recs = [], [], [], [], [], []
    with torch.no_grad():
        for item in gen_items:
            sc = item["scripts"][script]
            gp = f"{sc['passage']}\n\n{sc['question']}"
            prompt = f"### Instruction:\n{gp}\n\n### Response:\n"
            inp = tok(prompt, return_tensors="pt", truncation=True, max_length=768, return_token_type_ids=False).to("cuda")
            inp.pop("token_type_ids", None)
            in_len = inp["input_ids"].shape[1]
            torch.cuda.synchronize(); t0 = time.time()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gout = model.generate(
                    **inp, max_new_tokens=fair_max_new_tokens, do_sample=False,
                    pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, return_dict_in_generate=True,
                )
            torch.cuda.synchronize(); lat = time.time() - t0
            gids = gout.sequences[0][in_len:].tolist()
            n_out = len(gids)
            stopped = (tok.eos_token_id in gids) or (n_out < fair_max_new_tokens)
            looped = _check_rep_loop(gids)
            kv_mb = (2 * n_l * n_kv * hd * (in_len + n_out) * 2) / (1024 * 1024)
            resp = tok.decode(gids, skip_special_tokens=True)
            lats.append(lat); out_ts.append(n_out); kvs.append(kv_mb); eos_l.append(stopped); rep_l.append(looped)
            gen_recs.append({
                "id": item["id"], "prompt": gp, "reference_answer": sc["choices"][item["answer_idx"]],
                "response": resp, "in_tokens": in_len, "out_tokens": n_out,
                "latency_sec": round(lat, 3), "kv_cache_mb": round(kv_mb, 2),
                "eos_stop": stopped, "rep_loop": looped,
            })
    with open(run_dir / "gen_outputs.jsonl", "w", encoding="utf-8") as f:
        for r in gen_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 30-family Homograph Probe (180 items)
    hom_path = vol_root / "datasets/eval/homograph_probe_dataset.jsonl"
    hom_eval = {}
    if hom_path.exists():
        hom_items = [json.loads(l) for l in open(hom_path, encoding="utf-8")]
        hb = defaultdict(list)
        hlog = []
        for i, it in enumerate(hom_items):
            p_s = convert(it["prompt_dev"], script, seed=42 + i)
            ch_s = [convert(c, script, seed=1000 + i * 2 + j) for j, c in enumerate(it["choices_dev"])]
            pred, scores = score_choices(p_s, ch_s)
            ok = int(pred == it["gold_idx"])
            hb[(it["family_type"], it["context_type"])].append(ok)
            hlog.append({
                "label": run_tag, "probe_id": it["probe_id"], "family_id": it["family_id"],
                "family_type": it["family_type"], "context_type": it["context_type"],
                "gold_idx": it["gold_idx"], "pred_idx": pred, "correct": ok, "scores": scores,
            })
        with open(run_dir / "homograph_predictions.jsonl", "w", encoding="utf-8") as f:
            for r in hlog:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        hom_eval = {
            "homograph_coll_weak": round(float(np.mean(hb[("collision", "weak")])), 4),
            "homograph_coll_strong": round(float(np.mean(hb[("collision", "strong")])), 4),
            "homograph_ctrl_weak": round(float(np.mean(hb[("control", "weak")])), 4),
            "homograph_ctrl_strong": round(float(np.mean(hb[("control", "strong")])), 4),
        }

    lats_a = np.array(lats, dtype=float)
    meta = train_meta or {}
    sft_block = dict(meta.get("sft", {"sft_scale": "2k", "sft_lr": 1e-4, "sft_emb_lr": 2e-5, "sft_opt_steps": 375}))
    sft_block["post_sft_val"] = post_sft_val
    summary = {
        "run_tag": run_tag,
        "model_id": model_id,
        "script": script,
        "seed": seed,
        "gpu": torch.cuda.get_device_name(0),
        "precision": "bf16_lora",
        "tokenizer_rel": custom_tok_rel or "base",
        "bos_eos_ids": [tok.bos_token_id, tok.eos_token_id],
        "mean_init_stats": meta.get("mean_init_stats", {}),
        "cpt": meta.get("cpt", {}),
        "sft": sft_block,
        "eval": {
            "belebele_acc": round(bel_ok / len(bel_items), 4),
            "nepali_cls_raw_acc": round(float(np.mean([a == b for a, b in zip(yt, yp)])), 4),
            "nepali_cls_raw_macro_f1": round(float(f1_score(yt, yp, average="macro")), 4),
            "nepali_cls_batch_cal_acc": cal_cls_acc,
            "nepali_cls_batch_cal_macro_f1": cal_cls_f1,
            "english_arc_acc": round(arc_ok / len(arc_items), 4),
            **hom_eval,
        },
        "efficiency": {
            "fair_max_new_tokens": fair_max_new_tokens,
            "mean_out_tokens": round(float(np.mean(out_ts)), 1),
            "mean_lat_s": round(float(lats_a.mean()), 3),
            "p50_lat_s": round(float(np.percentile(lats_a, 50)), 3),
            "p90_lat_s": round(float(np.percentile(lats_a, 90)), 3),
            "p95_lat_s": round(float(np.percentile(lats_a, 95)), 3),
            "mean_kv_mb": round(float(np.mean(kvs)), 2),
            "peak_kv_mb": round(float(np.max(kvs)), 2),
            "eos_stop_rate": round(float(np.mean(eos_l)), 4),
            "truncation_rate": round(float(np.mean([(o >= fair_max_new_tokens) or (not e) for o, e in zip(out_ts, eos_l)])), 4),
            "rep_loop_rate": round(float(np.mean(rep_l)), 4),
        },
        "resume_eval_seconds": round(time.time() - t0_job, 1),
    }
    (run_dir / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    out_dir = vol_root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{run_tag}_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    vol.commit()
    print(f"FINISHED RESUME EVAL {run_tag} in {summary['resume_eval_seconds']}s: {json.dumps(summary['eval'])} | eff={json.dumps(summary['efficiency'])}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# 4. Local Entrypoint Orchestrator (--stage upload | core | extended | seeds | sync)
# ---------------------------------------------------------------------------
@app.local_entrypoint()
def main(stage: str = "core"):
    ws = Path.cwd()
    hf_token = os.environ.get("HF_TOKEN", "").strip()

    if stage == "upload":
        print(f"Uploading Phase 4B assets to Modal Volume `{VOL_NAME}`...")
        uploads = [
            # Code & calibration
            ("phase1_data/romanizer.py", "/code/romanizer.py"),
            ("phase1_outputs/rom_nat_calibration.json", "/code/rom_nat_calibration.json"),
            # Fixed & reference tokenizers
            ("step0_outputs/repaired_tokenizers/meta-llama__Llama-3.2-3B_ne_repaired_+8000_FIXED_v2.json", "/tokenizers/meta-llama__Llama-3.2-3B_ne_repaired_+8000_FIXED_v2.json"),
            ("phase4_supplemental/meta-llama__Llama-3.2-3B_ne_NAIVE_+8000_FIXED_v2.json", "/tokenizers/meta-llama__Llama-3.2-3B_ne_NAIVE_+8000_FIXED_v2.json"),
            ("step0_outputs/repaired_tokenizers/HuggingFaceTB__SmolLM2-1.7B_ne_repaired_+8000.json", "/tokenizers/HuggingFaceTB__SmolLM2-1.7B_ne_repaired_+8000.json"),
            ("step0_outputs/repaired_tokenizers/google__gemma-3-1b-pt_ne_extended_+8000.json", "/tokenizers/google__gemma-3-1b-pt_ne_extended_+8000.json"),
            # CPT train + val
            ("phase1_outputs/datasets/cpt/cpt_train_ne_devanagari.jsonl", "/datasets/cpt/cpt_train_ne_devanagari.jsonl"),
            ("phase1_outputs/datasets/cpt/cpt_train_ne_rom_std.jsonl", "/datasets/cpt/cpt_train_ne_rom_std.jsonl"),
            ("phase1_outputs/datasets/cpt/cpt_train_en_replay.jsonl", "/datasets/cpt/cpt_train_en_replay.jsonl"),
            ("phase1_outputs/datasets/cpt/cpt_val_ne_devanagari.jsonl", "/datasets/cpt/cpt_val_ne_devanagari.jsonl"),
            ("phase1_outputs/datasets/cpt/cpt_val_ne_rom_std.jsonl", "/datasets/cpt/cpt_val_ne_rom_std.jsonl"),
            ("phase1_outputs/datasets/cpt/cpt_val_ne_rom_nat.jsonl", "/datasets/cpt/cpt_val_ne_rom_nat.jsonl"),
            # SFT 2k
            ("phase1_outputs/datasets/sft/sft_2k_devanagari.jsonl", "/datasets/sft/sft_2k_devanagari.jsonl"),
            ("phase1_outputs/datasets/sft/sft_2k_rom_std.jsonl", "/datasets/sft/sft_2k_rom_std.jsonl"),
            # Eval benchmarks + Homograph probe
            ("phase1_outputs/datasets/eval/belebele_npi_4scripts.jsonl", "/datasets/eval/belebele_npi_4scripts.jsonl"),
            ("phase1_outputs/datasets/eval/nepali_cls_4scripts.jsonl", "/datasets/eval/nepali_cls_4scripts.jsonl"),
            ("phase1_outputs/datasets/eval/english_retention_arc400.jsonl", "/datasets/eval/english_retention_arc400.jsonl"),
            ("phase4_supplemental/homograph_probe_dataset.jsonl", "/datasets/eval/homograph_probe_dataset.jsonl"),
        ]
        # Upload datasets/tokenizers first (~380 MB)
        with vol.batch_upload(force=True) as batch:
            for loc_rel, rem in uploads:
                lp = ws / loc_rel
                assert lp.exists(), f"Missing local file: {lp}"
                batch.put_file(str(lp), rem)
        print(f"Uploaded {len(uploads)} data/tokenizer files!")

        # Upload existing c2, c5, c6 checkpoints for Page 3/4/5/6 inference audits
        for rname in [
            "medium_c2_dev_orig_cpt_sft_7p5Mw_sft2k_seed42",
            "medium_c5_rom_std_cpt_sft_7p5Mw_sft2k_seed42",
            "medium_c6_rom_nat_cpt_sft_7p5Mw_sft2k_seed42",
        ]:
            cdir = ws / "phase3_runs" / rname / "checkpoint"
            if (cdir / "adapter_model.safetensors").exists():
                print(f"  Uploading checkpoint {rname} (~1.8 GB)...")
                with vol.batch_upload(force=True) as batch:
                    batch.put_directory(str(cdir), f"/uploaded_ckpts/{rname}")
            else:
                print(f"  [WARN] Local checkpoint not found: {cdir}")
        print("Upload stage complete!")
        return

    if stage != "sync":
        assert hf_token, "Set HF_TOKEN env var first: export HF_TOKEN='hf_...'"

    if stage == "core":
        # 1. Run 7-point tokenizer audit first (CPU, ~20s)
        print("Step 1/3: Running 7-point Tokenizer Integrity Audit...")
        tok_rep = run_tokenizer_integrity_audit.remote(hf_token=hf_token)
        print("Tokenizer audit PASSED:", json.dumps(tok_rep.get("llama_c3_FIXED_v2_cpt_exposure"), indent=2))

        # 2. Launch Clean Llama c3_FIXED_v2 AND Clean Llama Naive +8k FIXED_v2 IN PARALLEL on 2 A100-40GBs!
        print("\nStep 2/3: Launching Clean Llama c3 (FIXED_v2) + Clean Llama Naive +8k (FIXED_v2) in parallel on A100-40GB...")
        f_c3 = train_and_eval_run.spawn(
            run_tag="medium_c3_dev_repaired_8k_FIXED_v2_7p5Mw_sft2k_seed42",
            model_id=LLAMA_ID,
            script="devanagari",
            do_cpt=True,
            cpt_max_words=7_500_000,
            custom_tok_rel="tokenizers/meta-llama__Llama-3.2-3B_ne_repaired_+8000_FIXED_v2.json",
            fair_max_new_tokens=160,
            seed=42,
            hf_token=hf_token,
        )
        f_naive = train_and_eval_run.spawn(
            run_tag="medium_ablation_naive_8k_FIXED_v2_7p5Mw_sft2k_seed42",
            model_id=LLAMA_ID,
            script="devanagari",
            do_cpt=True,
            cpt_max_words=7_500_000,
            custom_tok_rel="tokenizers/meta-llama__Llama-3.2-3B_ne_NAIVE_+8000_FIXED_v2.json",
            fair_max_new_tokens=258,
            seed=42,
            hf_token=hf_token,
        )
        res_c3 = f_c3.get()
        res_naive = f_naive.get()
        print("c3_FIXED_v2 eval:", json.dumps(res_c3["eval"]))
        print("naive_8k_FIXED_v2 eval:", json.dumps(res_naive["eval"]))

        # 3. Run all 3 inference audits (Forced Timing/VRAM, Full NeCCo ~1,295 + 298 logs, Frozen Causal Homograph)
        print("\nStep 3/3: Running Page 3/4/5/6 Inference Audits on A100-40GB...")
        aud = run_inference_review_audits.remote(hf_token=hf_token)
        print("Core stage COMPLETE! Run `modal run modal_phase4b_fix.py --stage sync` to pull results locally.")
        return

    if stage == "finish_core":
        print("Finishing remaining core evals (40-prompt gen + Homograph) from saved checkpoints + Step 3/3 audits...")
        meta_file = ws / "phase4b_fixes" / "core_train_meta.json"
        meta_map = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
        f_c3 = resume_eval_from_checkpoint.spawn(
            run_tag="medium_c3_dev_repaired_8k_FIXED_v2_7p5Mw_sft2k_seed42",
            model_id=LLAMA_ID,
            script="devanagari",
            custom_tok_rel="tokenizers/meta-llama__Llama-3.2-3B_ne_repaired_+8000_FIXED_v2.json",
            fair_max_new_tokens=160,
            seed=42,
            train_meta=meta_map.get("c3"),
            hf_token=hf_token,
        )
        f_naive = resume_eval_from_checkpoint.spawn(
            run_tag="medium_ablation_naive_8k_FIXED_v2_7p5Mw_sft2k_seed42",
            model_id=LLAMA_ID,
            script="devanagari",
            custom_tok_rel="tokenizers/meta-llama__Llama-3.2-3B_ne_NAIVE_+8000_FIXED_v2.json",
            fair_max_new_tokens=258,
            seed=42,
            train_meta=meta_map.get("naive"),
            hf_token=hf_token,
        )
        res_c3 = f_c3.get()
        res_naive = f_naive.get()
        print("c3_FIXED_v2 eval:", json.dumps(res_c3["eval"]))
        print("c3_FIXED_v2 eff:", json.dumps(res_c3["efficiency"]))
        print("naive_8k_FIXED_v2 eval:", json.dumps(res_naive["eval"]))
        print("naive_8k_FIXED_v2 eff:", json.dumps(res_naive["efficiency"]))

        print("\nStep 3/3: Running Page 3/4/5/6 Inference Audits on A100-40GB...")
        aud = run_inference_review_audits.remote(hf_token=hf_token)
        print("finish_core COMPLETE! Run `modal run modal_phase4b_fix.py --stage sync` to pull results locally.")
        return

    if stage == "extended":
        print("Launching Extended Review Fixes in parallel on 3 A100-40GBs (~$5.20 total)...")
        # 1. Matched-update Llama c3 (15M fresh Nepali words -> ~840 steps matching c2's 853 updates!)
        f_match = train_and_eval_run.spawn(
            run_tag="medium_c3_FIXED_v2_15Mw_matched_updates_sft2k_seed42",
            model_id=LLAMA_ID, script="devanagari", do_cpt=True, cpt_max_words=15_000_000,
            custom_tok_rel="tokenizers/meta-llama__Llama-3.2-3B_ne_repaired_+8000_FIXED_v2.json",
            fair_max_new_tokens=160, seed=42, hf_token=hf_token,
        )
        # 2. Clean SmolLM2 15M pilot with MATCHED differential SFT LR (1e-4 / 2e-5, fixing Page 6 SFT LR confound!)
        f_smol = train_and_eval_run.spawn(
            run_tag="poor_c3_dev_repaired_8k_15Mw_matched_sftLR_sft2k_seed42",
            model_id=SMOLLM_ID, script="devanagari", do_cpt=True, cpt_max_words=15_000_000,
            custom_tok_rel="tokenizers/HuggingFaceTB__SmolLM2-1.7B_ne_repaired_+8000.json",
            fair_max_new_tokens=160, seed=42, sft_lr=1e-4, sft_emb_lr=2e-5, hf_token=hf_token,
        )
        # 3. Full-parity Llama rom-std SFT-only (logs full BPB + 40-prompt gen + batch-calibrated Cls + Homograph!)
        f_romsft = train_and_eval_run.spawn(
            run_tag="medium_ablation_rom_std_sft_only_FULL_sft2k_seed42",
            model_id=LLAMA_ID, script="rom_std", do_cpt=False, cpt_max_words=0,
            custom_tok_rel=None, fair_max_new_tokens=228, seed=42, hf_token=hf_token,
        )
        for fut in [f_match, f_smol, f_romsft]:
            r = fut.get()
            print(f"DONE {r['run_tag']}: eval={r['eval']} | eff_p50={r['efficiency']['p50_lat_s']}s")
        print("Extended stage COMPLETE!")
        return

    if stage == "seeds":
        print("Launching 2 extra seeds (1337, 2026) x Llama (c2, c3_FIXED_v2, c5) in parallel (~$14.50 total)...")
        futs = []
        for s in [1337, 2026]:
            futs.append(train_and_eval_run.spawn(
                run_tag=f"medium_c2_dev_orig_cpt_sft_7p5Mw_sft2k_seed{s}",
                model_id=LLAMA_ID, script="devanagari", do_cpt=True, cpt_max_words=7_500_000,
                custom_tok_rel=None, fair_max_new_tokens=300, seed=s, hf_token=hf_token,
            ))
            futs.append(train_and_eval_run.spawn(
                run_tag=f"medium_c3_dev_repaired_8k_FIXED_v2_7p5Mw_sft2k_seed{s}",
                model_id=LLAMA_ID, script="devanagari", do_cpt=True, cpt_max_words=7_500_000,
                custom_tok_rel="tokenizers/meta-llama__Llama-3.2-3B_ne_repaired_+8000_FIXED_v2.json",
                fair_max_new_tokens=160, seed=s, hf_token=hf_token,
            ))
            futs.append(train_and_eval_run.spawn(
                run_tag=f"medium_c5_rom_std_cpt_sft_7p5Mw_sft2k_seed{s}",
                model_id=LLAMA_ID, script="rom_std", do_cpt=True, cpt_max_words=7_500_000,
                custom_tok_rel=None, fair_max_new_tokens=228, seed=s, hf_token=hf_token,
            ))
        for fut in futs:
            r = fut.get()
            print(f"DONE {r['run_tag']}: bel={r['eval']['belebele_acc']} | p50={r['efficiency']['p50_lat_s']}s | kv={r['efficiency']['peak_kv_mb']}MB")
        print("Multi-seed replication stage COMPLETE!")
        return

    if stage == "sync":
        fix_dir = ws / "phase4b_fixes"
        fix_dir.mkdir(parents=True, exist_ok=True)
        print(f"Syncing lightweight outputs from Modal Volume `{VOL_NAME}` -> {fix_dir}...")
        # Download /outputs/*
        for entry in vol.listdir("/outputs"):
            if entry.type == modal.volume.FileEntryType.FILE:
                dst = fix_dir / Path(entry.path).name
                with open(dst, "wb") as f:
                    for chunk in vol.read_file(entry.path):
                        f.write(chunk)
                print(f"  [SYNC] {dst.name}")
        # Download prediction JSONLs & gen_outputs.jsonl (NOT multi-GB safetensors!) from /runs/*
        for run_entry in vol.listdir("/runs"):
            rname = Path(run_entry.path).name
            rdir = fix_dir / "runs" / rname
            rdir.mkdir(parents=True, exist_ok=True)
            for fentry in vol.listdir(run_entry.path):
                fname = Path(fentry.path).name
                if fentry.type == modal.volume.FileEntryType.FILE and fname.endswith((".json", ".jsonl")):
                    dst = rdir / fname
                    with open(dst, "wb") as f:
                        for chunk in vol.read_file(fentry.path):
                            f.write(chunk)
                    print(f"  [SYNC] runs/{rname}/{fname}")

        # Auto-patch ONLY the 40 medium_c3 items in annotation_app/data/blind_items.json!
        c3_gen = fix_dir / "runs/medium_c3_dev_repaired_8k_FIXED_v2_7p5Mw_sft2k_seed42/gen_outputs.jsonl"
        blind_p = ws / "annotation_app/data/blind_items.json"
        key_p = ws / "phase4_human_eval/answer_key_PRIVATE.json"
        if c3_gen.exists() and blind_p.exists() and key_p.exists():
            bak_b = fix_dir / "blind_items_BEFORE_llama_c3_fix.json"
            bak_k = fix_dir / "answer_key_PRIVATE_BEFORE_llama_c3_fix.json"
            if not bak_b.exists():
                shutil.copy2(blind_p, bak_b)
                shutil.copy2(key_p, bak_k)
            new_gens = {r["id"]: r for r in (json.loads(l) for l in open(c3_gen, encoding="utf-8") if l.strip())}
            blind = json.loads(blind_p.read_text(encoding="utf-8"))
            key = json.loads(key_p.read_text(encoding="utf-8"))
            rep_n = 0
            for iid, meta in key.items():
                if meta.get("model_tier") == "medium" and meta.get("condition_id") == 3:
                    g = new_gens[meta["prompt_id"]]
                    blind["items"][iid]["response"] = g["response"]
                    meta["run_tag"] = "medium_c3_dev_repaired_8k_FIXED_v2_7p5Mw_sft2k_seed42"
                    meta["latency_sec"] = g["latency_sec"]
                    meta["out_tokens"] = g["out_tokens"]
                    meta["eos_stop"] = g["eos_stop"]
                    meta["rep_loop"] = g["rep_loop"]
                    rep_n += 1
            assert rep_n == 40, f"Expected 40 medium_c3 items, got {rep_n}"
            blind_p.write_text(json.dumps(blind, ensure_ascii=False, indent=2), encoding="utf-8")
            key_p.write_text(json.dumps(key, ensure_ascii=False, indent=2), encoding="utf-8")
            raw_b = blind_p.read_text(encoding="utf-8").lower()
            for leak in ["llama", "gemma", "smollm", "fixed_v2", "repaired_8k"]:
                assert leak not in raw_b, f"Leak detected: {leak}"
            print(f"\nPatched 40/40 medium_c3 items in annotation_app/data/blind_items.json (0 leaks)!")
        print("\nSync complete!")
        return

    raise ValueError(f"Unknown --stage={stage!r}. Choose one of: upload, core, extended, seeds, sync")
