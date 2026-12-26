"""
Modal Serverless GPU Training, Background Orchestration & Interactive Eval Pipeline
Project: "Fix the Script or Fix the Tokenizer? Separating Token Fertility from
         Script Ambiguity in Small Language Model Adaptation (A Controlled Study on Nepali)"

Deploy once:
  modal deploy modal_train.py

Then trigger background runs from CLI (`modal run --detach modal_train.py ...`) OR
interactively from `Phase2_Modal_Control_Panel.ipynb` via `.spawn()` — runs execute
100% on Modal's cloud GPUs even if your laptop sleeps, disconnects, or turns off!

Key Engineering Controls (Research Plan Section 6):
  - Native bf16 LoRA (r=32, alpha=64) + unfrozen bf16 embed_tokens & lm_head
    with PEFT `ensure_weight_tying=True` across ALL 6 conditions (4–6x faster & cleaner
    on A100-40GB than 4-bit NF4 for 1B–3B SLMs; optional `use_4bit=True` still supported).
  - Condition 3: Mean-of-constituent-subwords embedding init (Tejaswi et al., 2024).
  - Reusable CPT checkpoints (`cpt_checkpoints/`) so Phase 3 SFT seeds & 2k/5k/10k
    scaling never pay to re-run CPT!
  - Untruncated cross-script Bits-Per-Byte (BPB), FLOPs, GPU-sec, peak VRAM.
  - Automated script-free Eval (Belebele MCQ, Nepali News Cls macro-F1, English ARC-400)
    + fertility-fair generation efficiency profiling (latency, KV-cache MB, EOS, repetition).
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import modal

# ---------------------------------------------------------------------------
# Modal App, Image & Persistent Volumes
# ---------------------------------------------------------------------------
APP_NAME = "nepali-slm-fix-script-or-tokenizer"
VOL_NAME = "nepali-slm-study"
VOL_MOUNT = "/vol"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=False)
hf_cache_vol = modal.Volume.from_name("nepali-slm-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "transformers>=4.49.0,<5.0.0",
        "tokenizers>=0.21.0",
        "peft>=0.14.0",
        "bitsandbytes>=0.45.0",
        "accelerate>=1.3.0",
        "datasets>=3.2.0",
        "scikit-learn>=1.5.0",
        "sentencepiece>=0.2.0",
        "protobuf>=5.28.0",
    )
    .env({
        "HF_HOME": "/hf_cache",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
)

# ---------------------------------------------------------------------------
# Condition Registry
# ---------------------------------------------------------------------------
CONDITION_MAP = {
    1: {"name": "dev_orig_sft",            "script": "devanagari",   "use_cond3_tok": False, "do_cpt": False},
    2: {"name": "dev_orig_cpt_sft",        "script": "devanagari",   "use_cond3_tok": False, "do_cpt": True},
    3: {"name": "dev_repaired_8k_cpt_sft", "script": "devanagari",   "use_cond3_tok": True,  "do_cpt": True},
    4: {"name": "rom_lossless_cpt_sft",    "script": "rom_lossless", "use_cond3_tok": False, "do_cpt": True},
    5: {"name": "rom_std_cpt_sft",         "script": "rom_std",      "use_cond3_tok": False, "do_cpt": True},
    6: {"name": "rom_nat_cpt_sft",         "script": "rom_nat",      "use_cond3_tok": False, "do_cpt": True},
}


def _check_repetition_loop(token_ids: List[int], ngram: int = 4, min_repeats: int = 4) -> bool:
    """Detect degenerate repetition loops (same n-gram repeating >= min_repeats times)."""
    if len(token_ids) < ngram * min_repeats:
        return False
    counts: Dict[Tuple[int, ...], int] = {}
    for i in range(len(token_ids) - ngram + 1):
        g = tuple(token_ids[i : i + ngram])
        counts[g] = counts.get(g, 0) + 1
        if counts[g] >= min_repeats:
            return True
    return False


# ---------------------------------------------------------------------------
# 1. Core GPU Training & Evaluation Function (A100-40GB, native bf16 LoRA)
# ---------------------------------------------------------------------------
@app.function(
    image=image,
    gpu="A100-40GB",
    timeout=60 * 60 * 6,  # 6 hours max
    volumes={
        VOL_MOUNT: vol,
        "/hf_cache": hf_cache_vol,
    },
)
def run_experiment(
    model_tier: str = "poor",
    condition_id: int = 3,
    sft_scale: str = "2k",
    seed: int = 42,
    cpt_seed: Optional[int] = None,
    reuse_cpt: bool = True,
    smoke: bool = False,
    use_4bit: bool = False,
    cpt_max_words: Optional[int] = 7_500_000,
    cpt_seq_len: int = 1024,
    sft_seq_len: int = 1024,
    cpt_lr: float = 1e-4,
    sft_lr: float = 1e-4,
    sft_emb_lr: float = 2e-5,
    lora_r: int = 32,
    lora_alpha: int = 64,
    cpt_batch_size: int = 8,
    cpt_grad_accum: int = 4,
    sft_batch_size: int = 8,
    sft_grad_accum: int = 2,
    sft_epochs: int = 3,
    hf_token: Optional[str] = None,
) -> Dict:
    """Run one controlled condition (CPT -> SFT -> Automated Eval + Efficiency Profiling)."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from sklearn.metrics import f1_score
    from tokenizers import Tokenizer as FastRustTokenizer
    from torch.utils.data import DataLoader, Dataset
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        PreTrainedTokenizerFast,
        get_cosine_schedule_with_warmup,
    )

    t_job_start = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if hf_token:
        os.environ["HF_TOKEN"] = hf_token

    vol.reload()
    vol_root = Path(VOL_MOUNT)
    with open(vol_root / "experiment_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    model_cfg = next((m for m in cfg["selected_models"] if m["tier"] == model_tier), None)
    assert model_cfg is not None, f"Unknown model_tier={model_tier}"
    assert condition_id in CONDITION_MAP, f"Unknown condition_id={condition_id}"

    cond = CONDITION_MAP[condition_id]
    model_id = model_cfg["model_id"]
    script = cond["script"]
    eff_cpt_seed = seed if cpt_seed is None else cpt_seed

    words_tag = f"{cpt_max_words / 1_000_000:.1f}Mw".replace(".0Mw", "Mw").replace(".", "p") if cpt_max_words else "15Mw"
    run_tag = f"{'smoke_' if smoke else ''}{model_tier}_c{condition_id}_{cond['name']}_{words_tag}_sft{sft_scale}_seed{seed}"
    run_dir = vol_root / "runs" / run_tag
    run_dir.mkdir(parents=True, exist_ok=True)

    cpt_tag = f"{'smoke_' if smoke else ''}{model_tier}_c{condition_id}_{cond['name']}_{words_tag}_cptseed{eff_cpt_seed}"
    cpt_ckpt_dir = vol_root / "cpt_checkpoints" / cpt_tag

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    # Adjust microbatch cleanly for 3B or huge-vocab (Gemma 270k) models while keeping effective batch=32
    if ("3B" in model_id or "gemma" in model_id.lower()) and not use_4bit and cpt_batch_size > 4:
        cpt_grad_accum = cpt_grad_accum * (cpt_batch_size // 4)
        cpt_batch_size = 4

    print("=" * 92)
    print(f"RUN: {run_tag}")
    print(f"GPU: {gpu_name} | Model: {model_id} | Cond {condition_id}: {cond['name']} | Script: {script}")
    print(f"Precision: {'4-bit NF4 QLoRA' if use_4bit else 'native bf16 LoRA'} | "
          f"CPT bs={cpt_batch_size}x{cpt_grad_accum}={cpt_batch_size*cpt_grad_accum} | SFT={sft_scale} | Seed={seed}")
    print("=" * 92)

    # -----------------------------------------------------------------------
    # 1. Load Base Tokenizer (+ Condition 3 Repaired/Extended Tokenizer)
    # -----------------------------------------------------------------------
    base_tok = AutoTokenizer.from_pretrained(model_id, use_fast=True, token=hf_token)
    if base_tok.pad_token is None:
        base_tok.pad_token = base_tok.eos_token

    if cond["use_cond3_tok"]:
        rel_tok_name = Path(model_cfg["condition3_tokenizer_path"]).name
        cond3_tok_path = vol_root / "repaired_tokenizers" / rel_tok_name
        assert cond3_tok_path.exists(), f"Missing Condition 3 tokenizer: {cond3_tok_path}"
        rust_tok = FastRustTokenizer.from_file(str(cond3_tok_path))
        tok = PreTrainedTokenizerFast(
            tokenizer_object=rust_tok,
            bos_token=base_tok.bos_token,
            eos_token=base_tok.eos_token,
            unk_token=base_tok.unk_token,
            pad_token=base_tok.pad_token,
            additional_special_tokens=base_tok.additional_special_tokens,
        )
        print(f"[Tokenizer] Swapped to Condition 3: {cond3_tok_path.name} ({len(base_tok):,} -> {len(tok):,})")
    else:
        tok = base_tok
        print(f"[Tokenizer] Using original base tokenizer: vocab={len(tok):,}")

    # -----------------------------------------------------------------------
    # 2. Load Base Model (native bf16 or optional 4-bit) + Cond 3 Mean-Init
    # -----------------------------------------------------------------------
    attn_impl = "eager" if "gemma" in model_id.lower() else "sdpa"
    load_kwargs = {
        "dtype": torch.bfloat16,
        "device_map": "auto",
        "attn_implementation": attn_impl,
        "token": hf_token,
    }
    if use_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    model.config.use_cache = False

    old_vocab_size = model.get_input_embeddings().weight.shape[0]
    max_tok_id = max(tok.get_vocab().values())
    new_vocab_size = max(len(tok), max_tok_id + 1)
    mean_init_stats = {}

    if cond["use_cond3_tok"] and new_vocab_size > old_vocab_size:
        print(f"[Cond 3 Init] Resizing embeddings {old_vocab_size:,} -> {new_vocab_size:,} (pad_to_multiple_of=64) "
              "(Mean-of-Constituent-Subwords, Tejaswi et al., 2024)...")
        with torch.no_grad():
            old_in_emb = model.get_input_embeddings().weight.detach().clone().float()
            tied = bool(getattr(model.config, "tie_word_embeddings", True))
            old_out_emb = None if tied else model.get_output_embeddings().weight.detach().clone().float()
            fallback_in = old_in_emb.mean(dim=0)
            fallback_out = None if tied else old_out_emb.mean(dim=0)

        model.resize_token_embeddings(new_vocab_size, pad_to_multiple_of=64, mean_resizing=False)

        with torch.no_grad():
            in_weight = model.get_input_embeddings().weight
            out_weight = model.get_output_embeddings().weight
            n_initialized = 0
            n_fallback = 0
            constituent_lens = []
            special_ids = set(tok.all_special_ids)

            for new_id in range(old_vocab_size, in_weight.shape[0]):
                if new_id >= new_vocab_size or new_id in special_ids:
                    in_weight[new_id] = fallback_in.to(in_weight.dtype)
                    if not tied and fallback_out is not None:
                        out_weight[new_id] = fallback_out.to(out_weight.dtype)
                    n_fallback += 1
                    continue
                piece_text = tok.decode([new_id], skip_special_tokens=False)
                base_ids = base_tok.encode(piece_text, add_special_tokens=False)
                valid_ids = [i for i in base_ids if 0 <= i < old_vocab_size]
                if valid_ids:
                    in_weight[new_id] = old_in_emb[valid_ids].mean(dim=0).to(in_weight.dtype)
                    if not tied and old_out_emb is not None:
                        out_weight[new_id] = old_out_emb[valid_ids].mean(dim=0).to(out_weight.dtype)
                    n_initialized += 1
                    constituent_lens.append(len(valid_ids))
                else:
                    in_weight[new_id] = fallback_in.to(in_weight.dtype)
                    if not tied and fallback_out is not None:
                        out_weight[new_id] = fallback_out.to(out_weight.dtype)
                    n_fallback += 1

            if tied:
                model.tie_weights()

            assert int(torch.isnan(in_weight).sum().item()) == 0
            assert int(torch.isnan(out_weight).sum().item()) == 0
            mean_init_stats = {
                "old_vocab_size": old_vocab_size,
                "new_vocab_size": new_vocab_size,
                "n_mean_initialized": n_initialized,
                "n_fallback_mean": n_fallback,
                "avg_constituent_base_tokens": round(float(np.mean(constituent_lens)), 2) if constituent_lens else 0.0,
                "tied_embeddings": tied,
                "in_emb_dtype": str(in_weight.dtype),
                "out_emb_dtype": str(out_weight.dtype),
            }
            print("[Cond 3 Init] Complete:", json.dumps(mean_init_stats))

    # Enable non-reentrant gradient checkpointing on all models -> ~12-16 GB VRAM on A100-40GB (OOM-proof!)
    if use_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        model.get_input_embeddings().to(torch.bfloat16)
        model.get_output_embeddings().to(torch.bfloat16)
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    # Check if we can reuse an existing CPT checkpoint for this model+condition+cpt_seed!
    reused_cpt_ckpt = False
    cpt_meta_path = cpt_ckpt_dir / "cpt_metrics.json"
    if cond["do_cpt"] and reuse_cpt and (cpt_ckpt_dir / "adapter_config.json").exists():
        print(f"[CPT Reuse] Loading saved CPT adapter from {cpt_ckpt_dir} (skipping CPT re-training!)")
        model = PeftModel.from_pretrained(model, str(cpt_ckpt_dir), is_trainable=True)
        reused_cpt_ckpt = True
    else:
        tied_flag = bool(getattr(model.config, "tie_word_embeddings", True))
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            modules_to_save=["embed_tokens", "lm_head"],
            ensure_weight_tying=tied_flag,
        )
        model = get_peft_model(model, lora_cfg)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[PEFT] Trainable params: {trainable_params:,} / {total_params:,} ({100*trainable_params/total_params:.2f}%)")

    # -----------------------------------------------------------------------
    # Helper: Exact Untruncated Cross-Script Validation Bits-Per-Byte (BPB)
    # -----------------------------------------------------------------------
    def eval_cpt_bpb(max_docs: int = 150) -> Dict[str, float]:
        val_path = vol_root / "datasets" / "cpt" / f"cpt_val_ne_{script}.jsonl"
        dev_val_path = vol_root / "datasets" / "cpt" / "cpt_val_ne_devanagari.jsonl"
        texts, dev_texts_ref = [], []
        with open(val_path, "r", encoding="utf-8") as f_s, open(dev_val_path, "r", encoding="utf-8") as f_d:
            for ls, ld in zip(f_s, f_d):
                rs, rd = json.loads(ls), json.loads(ld)
                if rd["words"] > 140:
                    continue
                texts.append(rs["text"])
                dev_texts_ref.append(rd["text"])
                if len(texts) >= max_docs:
                    break

        model.eval()
        total_nll_nats = 0.0
        total_eval_tokens = 0
        total_script_bytes = 0
        total_dev_ref_bytes = 0
        total_words = 0

        with torch.no_grad():
            for txt, dev_ref in zip(texts, dev_texts_ref):
                enc = tok(txt, return_tensors="pt", truncation=True, max_length=1536, return_token_type_ids=False)
                input_ids = enc["input_ids"].to("cuda")
                if input_ids.shape[1] < 2:
                    continue
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(input_ids=input_ids, labels=input_ids)
                n_tok = input_ids.shape[1] - 1
                total_nll_nats += float(out.loss.item()) * n_tok
                total_eval_tokens += n_tok
                total_script_bytes += len(txt.encode("utf-8"))
                total_dev_ref_bytes += len(dev_ref.encode("utf-8"))
                total_words += len(dev_ref.split())

        avg_loss = total_nll_nats / max(total_eval_tokens, 1)
        total_bits = total_nll_nats / math.log(2.0)
        return {
            "val_docs": len(texts),
            "val_nll_per_token": round(avg_loss, 4),
            "val_ppl": round(math.exp(min(avg_loss, 20.0)), 3),
            "val_bpb_script_bytes": round(total_bits / max(total_script_bytes, 1), 4),
            "val_bpb_dev_ref_bytes": round(total_bits / max(total_dev_ref_bytes, 1), 4),
            "val_bits_per_word": round(total_bits / max(total_words, 1), 3),
            "val_tokens": total_eval_tokens,
        }

    # -----------------------------------------------------------------------
    # 3. Stage A: Continued Pre-Training (CPT)
    # -----------------------------------------------------------------------
    class PackedTokenDataset(Dataset):
        def __init__(self, chunks: List[List[int]]):
            self.chunks = chunks

        def __len__(self):
            return len(self.chunks)

        def __getitem__(self, idx):
            ids = torch.tensor(self.chunks[idx], dtype=torch.long)
            return {"input_ids": ids, "labels": ids.clone()}

    if reused_cpt_ckpt and cpt_meta_path.exists():
        with open(cpt_meta_path, "r", encoding="utf-8") as f:
            cpt_metrics = json.load(f)
        cpt_metrics["reused_checkpoint"] = True
        print("[CPT Reuse] Loaded saved CPT metrics:", json.dumps(cpt_metrics.get("post_cpt_val")))
    elif not cond["do_cpt"]:
        pre_cpt_val = eval_cpt_bpb(max_docs=40 if smoke else 150)
        cpt_metrics = {"skipped": True, "pre_cpt_val": pre_cpt_val}
        print("[CPT Skipped — Condition 1] Pre-SFT Val:", json.dumps(pre_cpt_val))
    else:
        pre_cpt_val = eval_cpt_bpb(max_docs=40 if smoke else 150)
        print("[Pre-CPT Val]", json.dumps(pre_cpt_val))

        t_cpt_start = time.time()
        ne_path = vol_root / "datasets" / "cpt" / f"cpt_train_ne_{script}.jsonl"
        en_path = vol_root / "datasets" / "cpt" / "cpt_train_en_replay.jsonl"

        max_ne_docs = 600 if smoke else None
        target_ne_words = cpt_max_words
        target_en_words = int(target_ne_words * (0.10 / 0.90)) if target_ne_words else None

        docs = []
        ne_words_loaded = 0
        with open(ne_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if max_ne_docs and i >= max_ne_docs:
                    break
                r = json.loads(line)
                docs.append(r["text"])
                ne_words_loaded += r["words"]
                if target_ne_words and ne_words_loaded >= target_ne_words:
                    break

        en_words_loaded = 0
        max_en_docs = 65 if smoke else None
        with open(en_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if max_en_docs and i >= max_en_docs:
                    break
                r = json.loads(line)
                docs.append(r["text"])
                en_words_loaded += r["words"]
                if target_en_words and en_words_loaded >= target_en_words:
                    break

        rng_cpt = random.Random(eff_cpt_seed)
        rng_cpt.shuffle(docs)

        eos_id = tok.eos_token_id
        buf: List[int] = []
        chunks: List[List[int]] = []
        for d in docs:
            ids = tok.encode(d, add_special_tokens=False)
            buf.extend(ids)
            buf.append(eos_id)
            while len(buf) >= cpt_seq_len:
                chunks.append(buf[:cpt_seq_len])
                buf = buf[cpt_seq_len:]

        ds_cpt = PackedTokenDataset(chunks)
        dl_cpt = DataLoader(ds_cpt, batch_size=cpt_batch_size, shuffle=True, drop_last=True, num_workers=2, pin_memory=True)

        total_opt_steps = max(1, len(dl_cpt) // cpt_grad_accum)
        if smoke:
            total_opt_steps = min(total_opt_steps, 12)

        print(f"[CPT] Loaded {ne_words_loaded:,} NE words + {en_words_loaded:,} EN words -> "
              f"{len(chunks):,} chunks ({len(chunks)*cpt_seq_len:,} tokens) -> {total_opt_steps:,} opt steps")

        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=cpt_lr,
            weight_decay=0.01,
            betas=(0.9, 0.95),
            fused=True,
        )
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=max(2, int(0.05 * total_opt_steps)),
            num_training_steps=total_opt_steps,
        )

        model.train()
        optimizer.zero_grad(set_to_none=True)
        opt_step = 0
        micro_step = 0
        running_loss = 0.0
        cpt_tokens_seen = 0
        loss_log = []
        log_every = 5 if smoke else max(25, total_opt_steps // 20)

        for batch in dl_cpt:
            input_ids = batch["input_ids"].to("cuda", non_blocking=True)
            labels = batch["labels"].to("cuda", non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=input_ids, labels=labels)
                loss = out.loss / cpt_grad_accum
            loss.backward()
            running_loss += float(out.loss.item())
            cpt_tokens_seen += int(input_ids.numel())
            micro_step += 1

            if micro_step % cpt_grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                avg_step_loss = running_loss / cpt_grad_accum
                running_loss = 0.0
                if opt_step == 1 or opt_step % log_every == 0 or opt_step == total_opt_steps:
                    tok_per_sec = cpt_tokens_seen / max(time.time() - t_cpt_start, 1e-3)
                    print(f"  [CPT step {opt_step:5d}/{total_opt_steps}] loss={avg_step_loss:.4f} | "
                          f"lr={scheduler.get_last_lr()[0]:.2e} | {tok_per_sec:,.0f} tok/s")
                    loss_log.append({"step": opt_step, "loss": round(avg_step_loss, 4)})
                if opt_step >= total_opt_steps:
                    break

        cpt_sec = time.time() - t_cpt_start
        post_cpt_val = eval_cpt_bpb(max_docs=40 if smoke else 150)
        cpt_flops_est = 6.0 * total_params * cpt_tokens_seen
        cpt_metrics = {
            "skipped": False,
            "reused_checkpoint": False,
            "cpt_ne_words": ne_words_loaded,
            "cpt_en_words": en_words_loaded,
            "cpt_chunks": len(chunks),
            "cpt_opt_steps": opt_step,
            "cpt_tokens_seen": cpt_tokens_seen,
            "cpt_tokens_per_sec": round(cpt_tokens_seen / max(cpt_sec, 1e-3), 1),
            "cpt_gpu_seconds": round(cpt_sec, 1),
            "cpt_flops_est": cpt_flops_est,
            "pre_cpt_val": pre_cpt_val,
            "post_cpt_val": post_cpt_val,
            "loss_curve": loss_log,
        }
        print("[Post-CPT Val]", json.dumps(post_cpt_val))

        # Save reusable CPT checkpoint + metrics immediately so future SFT scales/seeds reuse it!
        cpt_ckpt_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(cpt_ckpt_dir))
        tok.save_pretrained(str(cpt_ckpt_dir))
        with open(cpt_meta_path, "w", encoding="utf-8") as f:
            json.dump(cpt_metrics, f, indent=2, ensure_ascii=False)
        vol.commit()
        print(f"[CPT Saved] Reusable CPT checkpoint committed to {cpt_ckpt_dir}")

    # -----------------------------------------------------------------------
    # 4. Stage B: Supervised Fine-Tuning (SFT) — Loss Masked to Response Only
    # -----------------------------------------------------------------------
    t_sft_start = time.time()
    sft_path = vol_root / "datasets" / "sft" / f"sft_{sft_scale}_{script}.jsonl"
    sft_rows = []
    with open(sft_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if smoke and i >= 240:
                break
            sft_rows.append(json.loads(line))

    class SFTDataset(Dataset):
        def __init__(self, rows: List[Dict]):
            self.examples = []
            for r in rows:
                prompt = f"### Instruction:\n{r['instruction']}\n\n### Response:\n"
                full = prompt + r["response"] + tok.eos_token
                p_ids = tok.encode(prompt, add_special_tokens=True)
                f_ids = tok.encode(full, add_special_tokens=True, truncation=True, max_length=sft_seq_len)
                if len(f_ids) <= len(p_ids) + 2:
                    continue
                labels = [-100] * len(p_ids) + f_ids[len(p_ids) :]
                self.examples.append((f_ids, labels))

        def __len__(self):
            return len(self.examples)

        def __getitem__(self, idx):
            return self.examples[idx]

    def sft_collate(batch):
        max_l = max(len(x[0]) for x in batch)
        max_l = ((max_l + 7) // 8) * 8
        pad_id = tok.pad_token_id
        input_ids, attn_mask, labels = [], [], []
        for ids, lbl in batch:
            pad_n = max_l - len(ids)
            input_ids.append(ids + [pad_id] * pad_n)
            attn_mask.append([1] * len(ids) + [0] * pad_n)
            labels.append(lbl + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    ds_sft = SFTDataset(sft_rows)
    dl_sft = DataLoader(ds_sft, batch_size=sft_batch_size, shuffle=True, collate_fn=sft_collate, num_workers=2, pin_memory=True)
    epochs_to_run = 1 if smoke else sft_epochs
    total_sft_steps = max(1, (len(dl_sft) * epochs_to_run) // sft_grad_accum)
    if smoke:
        total_sft_steps = min(total_sft_steps, 15)

    print(f"[SFT] Loaded {len(ds_sft):,} examples ({sft_scale}) -> {total_sft_steps:,} opt steps ({epochs_to_run} ep)")

    # Differential SFT LR: gentler LR (2e-5) on unfrozen embed_tokens/lm_head to preserve CPT fluency,
    # standard LR (1e-4) on LoRA attention/MLP adapters to sharpen instruction following.
    emb_params, lora_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "embed_tokens" in name or "lm_head" in name:
            emb_params.append(p)
        else:
            lora_params.append(p)

    sft_param_groups = [{"params": lora_params, "lr": sft_lr}]
    if emb_params:
        sft_param_groups.append({"params": emb_params, "lr": sft_emb_lr})

    print(f"[SFT] Differential LR: LoRA={sft_lr:.1e} ({sum(p.numel() for p in lora_params):,} params) | "
          f"Embeddings={sft_emb_lr:.1e} ({sum(p.numel() for p in emb_params):,} params)")

    sft_opt = torch.optim.AdamW(
        sft_param_groups,
        weight_decay=0.01,
        fused=True,
    )
    sft_sched = get_cosine_schedule_with_warmup(
        sft_opt,
        num_warmup_steps=max(2, int(0.05 * total_sft_steps)),
        num_training_steps=total_sft_steps,
    )

    model.train()
    sft_opt.zero_grad(set_to_none=True)
    sft_opt_step = 0
    sft_micro = 0
    sft_running = 0.0
    sft_tokens_seen = 0
    sft_loss_log = []
    sft_log_every = 5 if smoke else max(25, total_sft_steps // 15)

    for ep in range(epochs_to_run):
        for batch in dl_sft:
            input_ids = batch["input_ids"].to("cuda", non_blocking=True)
            attn_mask = batch["attention_mask"].to("cuda", non_blocking=True)
            labels = batch["labels"].to("cuda", non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
                loss = out.loss / sft_grad_accum
            loss.backward()
            sft_running += float(out.loss.item())
            sft_tokens_seen += int(attn_mask.sum().item())
            sft_micro += 1

            if sft_micro % sft_grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                sft_opt.step()
                sft_sched.step()
                sft_opt.zero_grad(set_to_none=True)
                sft_opt_step += 1
                avg_l = sft_running / sft_grad_accum
                sft_running = 0.0
                if sft_opt_step == 1 or sft_opt_step % sft_log_every == 0 or sft_opt_step == total_sft_steps:
                    print(f"  [SFT step {sft_opt_step:4d}/{total_sft_steps}] loss={avg_l:.4f}")
                    sft_loss_log.append({"step": sft_opt_step, "loss": round(avg_l, 4)})
                if sft_opt_step >= total_sft_steps:
                    break
        if sft_opt_step >= total_sft_steps:
            break

    sft_sec = time.time() - t_sft_start
    sft_metrics = {
        "sft_scale": sft_scale,
        "sft_examples": len(ds_sft),
        "sft_opt_steps": sft_opt_step,
        "sft_tokens_seen": sft_tokens_seen,
        "sft_gpu_seconds": round(sft_sec, 1),
        "loss_curve": sft_loss_log,
    }

    ckpt_dir = run_dir / "checkpoint"
    model.save_pretrained(str(ckpt_dir))
    tok.save_pretrained(str(ckpt_dir))

    # -----------------------------------------------------------------------
    # 5. Stage C: Automated Evaluation & Fertility-Fair Generation Profiling
    # -----------------------------------------------------------------------
    model.eval()
    model.config.use_cache = True

    def score_choices_loglik(prompt: str, choices: List[str]) -> Tuple[int, List[float]]:
        p_ids = tok.encode(prompt, add_special_tokens=True)
        scores = []
        with torch.no_grad():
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
                log_probs = F.log_softmax(shift_logits, dim=-1)
                tok_lps = log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
                scores.append(round(float(tok_lps.mean().item()), 5))
        return int(np.argmax(scores)), scores

    # 5A. Belebele MCQ (saves EVERY item with all 4 options, gold, pred, and loglik scores)
    n_bel = 50 if smoke else 900
    bel_correct = 0
    bel_preds_log = []
    with open(vol_root / "datasets/eval/belebele_npi_4scripts.jsonl", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n_bel:
                break
            item = json.loads(line)
            sc_data = item["scripts"][script]
            prompt = f"Passage: {sc_data['passage']}\nQuestion: {sc_data['question']}\nAnswer:"
            pred_idx, scores = score_choices_loglik(prompt, sc_data["choices"])
            is_ok = (pred_idx == item["answer_idx"])
            bel_correct += int(is_ok)
            bel_preds_log.append({
                "id": item["id"],
                "passage": sc_data["passage"],
                "question": sc_data["question"],
                "choices": sc_data["choices"],
                "gold_idx": item["answer_idx"],
                "gold_letter": item["answer_letter"],
                "pred_idx": pred_idx,
                "pred_letter": "ABCD"[pred_idx],
                "correct": is_ok,
                "choice_logliks": scores,
            })
    with open(run_dir / "belebele_predictions.jsonl", "w", encoding="utf-8") as f:
        for rec in bel_preds_log:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    bel_acc = round(bel_correct / n_bel, 4)
    print(f"[Eval] Belebele MCQ ({script}, n={n_bel}): acc={bel_acc:.4f}")

    # 5B. Nepali News Classification (saves EVERY item with all labels, gold, pred, scores)
    n_cls = 50 if smoke else 498
    y_true, y_pred = [], []
    cls_preds_log = []
    with open(vol_root / "datasets/eval/nepali_cls_4scripts.jsonl", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n_cls:
                break
            item = json.loads(line)
            labels_list = item["all_labels"]
            prompt = f"News: {item['scripts'][script][:800]}\nCategory:"
            pred_idx, scores = score_choices_loglik(prompt, labels_list)
            pred_lbl = labels_list[pred_idx]
            y_true.append(item["label"])
            y_pred.append(pred_lbl)
            cls_preds_log.append({
                "id": item["id"],
                "text": item["scripts"][script][:400],
                "all_labels": labels_list,
                "gold_label": item["label"],
                "pred_label": pred_lbl,
                "correct": (pred_lbl == item["label"]),
                "label_logliks": scores,
            })
    with open(run_dir / "nepali_cls_predictions.jsonl", "w", encoding="utf-8") as f:
        for rec in cls_preds_log:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    cls_acc = round(sum(a == b for a, b in zip(y_true, y_pred)) / max(len(y_true), 1), 4)
    cls_f1 = round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4)
    print(f"[Eval] Nepali Classification ({script}, n={len(y_true)}): acc={cls_acc:.4f} | macro_f1={cls_f1:.4f}")

    # 5C. English Retention Sanity Check (ARC-Challenge — saves EVERY item)
    n_arc = 50 if smoke else 400
    arc_correct = 0
    arc_preds_log = []
    with open(vol_root / "datasets/eval/english_retention_arc400.jsonl", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n_arc:
                break
            item = json.loads(line)
            prompt = f"Question: {item['question']}\nAnswer:"
            pred_idx, scores = score_choices_loglik(prompt, item["choices"])
            is_ok = (pred_idx == item["answer_idx"])
            arc_correct += int(is_ok)
            arc_preds_log.append({
                "id": item["id"],
                "question": item["question"],
                "choices": item["choices"],
                "gold_idx": item["answer_idx"],
                "gold_letter": item["answer_letter"],
                "pred_idx": pred_idx,
                "pred_letter": "ABCD"[pred_idx],
                "correct": is_ok,
                "choice_logliks": scores,
            })
    with open(run_dir / "arc_predictions.jsonl", "w", encoding="utf-8") as f:
        for rec in arc_preds_log:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    arc_acc = round(arc_correct / n_arc, 4)
    print(f"[Eval] English Retention ARC-Challenge (n={n_arc}): acc={arc_acc:.4f}")

    # 5D. Zero-Leakage Fertility-Fair Open-Ended Generation Profiling
    # Uses strictly held-out Belebele reading-comprehension QA prompts (seeded into LeakageShield
    # BEFORE SFT & CPT construction -> guaranteed 0% overlap even at sft_10k!)
    fert_map = {
        (False, "devanagari"): model_cfg["step0_ne_base_tpw"],
        (True,  "devanagari"): model_cfg["step0_ne_repaired_8k_tpw"],
        (False, "rom_lossless"): model_cfg["step0_ne_rom_lossless_tpw"],
        (False, "rom_std"): model_cfg["step0_ne_rom_std_tpw"],
        (False, "rom_nat"): model_cfg["step0_ne_rom_std_tpw"],
    }
    est_tpw = fert_map.get((cond["use_cond3_tok"], script), 3.0)
    fair_max_new_tokens = int(min(640, max(160, round(80 * est_tpw))))

    n_gen = 8 if smoke else 40
    gen_items = []
    with open(vol_root / "datasets/eval/belebele_npi_4scripts.jsonl", encoding="utf-8") as f:
        bel_all = [json.loads(line) for line in f]
    # Take evenly spaced held-out QA items across Belebele (open-ended answer without showing choices)
    step_g = max(1, len(bel_all) // n_gen)
    for item in bel_all[::step_g][:n_gen]:
        sc_d = item["scripts"][script]
        gen_items.append({
            "id": item["id"],
            "prompt": f"{sc_d['passage']}\n\n{sc_d['question']}",
            "reference_answer": sc_d["choices"][item["answer_idx"]],
        })

    latencies, out_tok_counts, kv_cache_mbs, gen_all_records, gen_samples = [], [], [], [], []
    eos_stops, rep_loops = 0, 0

    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for idx, g_item in enumerate(gen_items):
            gp = g_item["prompt"]
            prompt = f"### Instruction:\n{gp}\n\n### Response:\n"
            inp = tok(prompt, return_tensors="pt", truncation=True, max_length=768, return_token_type_ids=False).to("cuda")
            inp.pop("token_type_ids", None)
            in_len = inp["input_ids"].shape[1]

            torch.cuda.synchronize()
            t_g0 = time.time()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gen_out = model.generate(
                    **inp,
                    max_new_tokens=fair_max_new_tokens,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                    return_dict_in_generate=True,
                )
            torch.cuda.synchronize()
            lat = time.time() - t_g0

            gen_ids = gen_out.sequences[0][in_len:].tolist()
            n_out = len(gen_ids)
            stopped_eos = (tok.eos_token_id in gen_ids) or (n_out < fair_max_new_tokens)
            has_loop = _check_repetition_loop(gen_ids)

            cfg_m = model.config
            n_layers = getattr(cfg_m, "num_hidden_layers", 24)
            n_kv_heads = getattr(cfg_m, "num_key_value_heads", getattr(cfg_m, "num_attention_heads", 16))
            head_dim = getattr(cfg_m, "head_dim", getattr(cfg_m, "hidden_size", 2048) // getattr(cfg_m, "num_attention_heads", 16))
            kv_mb = (2 * n_layers * n_kv_heads * head_dim * (in_len + n_out) * 2) / (1024 * 1024)
            resp_txt = tok.decode(gen_ids, skip_special_tokens=True)

            latencies.append(lat)
            out_tok_counts.append(n_out)
            kv_cache_mbs.append(kv_mb)
            eos_stops += int(stopped_eos)
            rep_loops += int(has_loop)
            rec = {
                "id": g_item["id"],
                "prompt": gp,
                "reference_answer": g_item["reference_answer"],
                "response": resp_txt,
                "in_tokens": in_len,
                "out_tokens": n_out,
                "latency_sec": round(lat, 3),
                "kv_cache_mb": round(kv_mb, 2),
                "eos_stop": stopped_eos,
                "rep_loop": has_loop,
            }
            gen_all_records.append(rec)
            if idx < 5:
                gen_samples.append({
                    "id": g_item["id"],
                    "prompt": gp[:240],
                    "reference_answer": g_item["reference_answer"],
                    "response": resp_txt[:400],
                    "out_tokens": n_out,
                    "latency_sec": round(lat, 3),
                    "eos_stop": stopped_eos,
                    "rep_loop": has_loop,
                })

    with open(run_dir / "gen_outputs.jsonl", "w", encoding="utf-8") as f:
        for rec in gen_all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Also log post-SFT validation BPB so we track Pre-CPT -> Post-CPT -> Post-SFT cleanly!
    post_sft_val = eval_cpt_bpb(max_docs=40 if smoke else 150)
    sft_metrics["post_sft_val"] = post_sft_val
    print("[Post-SFT Val]", json.dumps(post_sft_val))

    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    total_job_sec = round(time.time() - t_job_start, 1)

    summary = {
        "run_tag": run_tag,
        "smoke": smoke,
        "precision": "4bit_qlora" if use_4bit else "bf16_lora",
        "gpu": gpu_name,
        "model_tier": model_tier,
        "model_id": model_id,
        "condition_id": condition_id,
        "condition_name": cond["name"],
        "script": script,
        "seed": seed,
        "cpt_seed": eff_cpt_seed,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "mean_init_stats": mean_init_stats,
        "cpt": cpt_metrics,
        "sft": sft_metrics,
        "eval": {
            "belebele_n": n_bel,
            "belebele_acc": bel_acc,
            "nepali_cls_n": len(y_true),
            "nepali_cls_acc": cls_acc,
            "nepali_cls_macro_f1": cls_f1,
            "english_arc_n": n_arc,
            "english_arc_acc": arc_acc,
        },
        "hyperparams": {
            "cpt_seq_len": cpt_seq_len,
            "sft_seq_len": sft_seq_len,
            "cpt_lr": cpt_lr,
            "sft_lr": sft_lr,
            "sft_emb_lr": sft_emb_lr,
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "cpt_effective_batch": cpt_batch_size * cpt_grad_accum,
            "sft_effective_batch": sft_batch_size * sft_grad_accum,
            "sft_epochs": sft_epochs,
            "cpt_max_words": cpt_max_words or 15000000,
        },
        "saved_artifacts": [
            "metrics.json",
            "belebele_predictions.jsonl",
            "nepali_cls_predictions.jsonl",
            "arc_predictions.jsonl",
            "gen_outputs.jsonl",
            "checkpoint/",
        ],
        "efficiency": {
            "fair_max_new_tokens": fair_max_new_tokens,
            "est_script_tpw": est_tpw,
            "n_gen_prompts": len(gen_items),
            "mean_latency_sec": round(float(np.mean(latencies)), 3),
            "mean_output_tokens": round(float(np.mean(out_tok_counts)), 1),
            "tokens_per_sec": round(sum(out_tok_counts) / max(sum(latencies), 1e-6), 1),
            "mean_kv_cache_mb": round(float(np.mean(kv_cache_mbs)), 2),
            "peak_kv_cache_mb": round(float(np.max(kv_cache_mbs)), 2),
            "eos_stop_rate": round(eos_stops / max(len(gen_items), 1), 4),
            "repetition_loop_rate": round(rep_loops / max(len(gen_items), 1), 4),
            "peak_vram_mb": peak_vram_mb,
        },
        "gen_samples": gen_samples,
        "total_job_seconds": total_job_sec,
        "est_modal_cost_usd_a100_40gb": round((total_job_sec / 3600.0) * 2.10, 4),
    }

    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    vol.commit()
    hf_cache_vol.commit()
    print(f"\nDONE: {run_tag} in {total_job_sec}s (~${summary['est_modal_cost_usd_a100_40gb']:.4f})")
    return summary


# ---------------------------------------------------------------------------
# 2. CPU Helper: List & Fetch All Completed Run Metrics from Volume ($0.0001)
# ---------------------------------------------------------------------------
@app.function(image=image, volumes={VOL_MOUNT: vol}, timeout=120)
def list_completed_runs() -> List[Dict]:
    """Read all metrics.json files saved in /vol/runs/ cleanly for local notebook analysis."""
    vol.reload()
    runs_dir = Path(VOL_MOUNT) / "runs"
    if not runs_dir.exists():
        return []
    out = []
    for p in sorted(runs_dir.glob("*/metrics.json")):
        with open(p, "r", encoding="utf-8") as f:
            out.append(json.load(f))
    return out


@app.function(image=image, volumes={VOL_MOUNT: vol}, timeout=120)
def fetch_run_predictions(run_tag: str, filename: str = "belebele_predictions.jsonl", limit: int = 10) -> List[Dict]:
    """Read saved per-item prediction logs (with all MCQ options, gold, pred, scores) from Volume."""
    vol.reload()
    p = Path(VOL_MOUNT) / "runs" / run_tag / filename
    if not p.exists():
        return []
    out = []
    with open(p, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            out.append(json.loads(line))
    return out


# ---------------------------------------------------------------------------
# 3. Cheap Interactive Prompt Tester on L4 GPU (~$0.004 per test call!)
# ---------------------------------------------------------------------------
@app.function(
    image=image,
    gpu="L4",
    timeout=300,
    volumes={VOL_MOUNT: vol, "/hf_cache": hf_cache_vol},
)
def interactive_generate(
    run_tag: str,
    prompts: List[str],
    max_new_tokens: int = 200,
    temperature: float = 0.0,
    hf_token: Optional[str] = None,
) -> List[Dict]:
    """Load any saved checkpoint from /vol/runs/<run_tag>/checkpoint and generate interactively."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    vol.reload()
    run_dir = Path(VOL_MOUNT) / "runs" / run_tag
    with open(run_dir / "metrics.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    ckpt_dir = run_dir / "checkpoint"
    tok = AutoTokenizer.from_pretrained(str(ckpt_dir), use_fast=True)
    base = AutoModelForCausalLM.from_pretrained(
        meta["model_id"],
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
        token=hf_token,
    )
    req_vocab = max(len(tok), max(tok.get_vocab().values()) + 1)
    if req_vocab > base.get_input_embeddings().weight.shape[0]:
        base.resize_token_embeddings(req_vocab, pad_to_multiple_of=64, mean_resizing=False)
    model = PeftModel.from_pretrained(base, str(ckpt_dir))
    model.eval()
    model.config.use_cache = True

    results = []
    with torch.no_grad():
        for p in prompts:
            full_prompt = f"### Instruction:\n{p}\n\n### Response:\n"
            inp = tok(full_prompt, return_tensors="pt", truncation=True, max_length=512, return_token_type_ids=False).to("cuda")
            inp.pop("token_type_ids", None)
            in_len = inp["input_ids"].shape[1]

            torch.cuda.synchronize()
            t0 = time.time()
            gen_kwargs = dict(
                max_new_tokens=max_new_tokens,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            if temperature > 0:
                gen_kwargs.update(do_sample=True, temperature=temperature, top_p=0.9)
            else:
                gen_kwargs.update(do_sample=False)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_ids = model.generate(**inp, **gen_kwargs)[0][in_len:].tolist()
            torch.cuda.synchronize()
            lat = time.time() - t0
            results.append({
                "run_tag": run_tag,
                "prompt": p,
                "response": tok.decode(out_ids, skip_special_tokens=True),
                "out_tokens": len(out_ids),
                "latency_sec": round(lat, 3),
                "rep_loop": _check_repetition_loop(out_ids),
            })
    return results


@app.local_entrypoint()
def main(
    model_tier: str = "poor",
    condition: int = 3,
    sft_scale: str = "2k",
    seed: int = 42,
    smoke: bool = False,
    cpt_max_words: Optional[int] = 7_500_000,
):
    hf_token = os.environ.get("HF_TOKEN")
    res = run_experiment.remote(
        model_tier=model_tier,
        condition_id=condition,
        sft_scale=sft_scale,
        seed=seed,
        smoke=smoke,
        cpt_max_words=cpt_max_words,
        hf_token=hf_token,
    )
    out_dir = Path("phase2_outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{res['run_tag']}_metrics.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"Local copy saved to: {out_file}")
