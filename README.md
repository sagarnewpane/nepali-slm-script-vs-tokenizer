<div align="center">

# Fix the Script or Fix the Tokenizer?

### Separating Token Fertility from Script Ambiguity in Small Language Model Adaptation (Nepali)

[![Live Blind Eval App](https://img.shields.io/badge/Blind%20Human%20Eval-Live%20on%20Vercel-254EDB?style=flat-square)](https://nepali-slm-blind-eval.vercel.app)
[![Hugging Face Models](https://img.shields.io/badge/Models-Hugging%20Face%20Hub-FFD21E?style=flat-square&logo=huggingface&logoColor=000)](https://huggingface.co/newpane/nepali-slm-script-vs-tokenizer)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-15803D?style=flat-square)](LICENSE)

*A controlled three-system study comparing native Devanagari tokenizer repair (`+8k` script-scoped BPE) against three Romanization regimes (`rom-lossless`, `rom-std`, and empirically calibrated `rom-nat`) under a fixed Nepali word budget.*

</div>

---

## Core Takeaway

> **Under a fixed Nepali word budget (`7.5M` words CPT + `2k` native Nepali SFT), shorter token sequences consistently reduce KV-cache memory, while response latency, generation stability, and downstream answer quality depend jointly on model architecture, fixed-word gradient update count, and evaluation task.**

We evaluate three open-weight Small Language Model (SLM) families spanning the Devanagari tokenization fertility spectrum:

| Model Family | Baseline Devanagari Fertility | Role in Study |
| :--- | :---: | :--- |
| **`HuggingFaceTB/SmolLM2-1.7B`** | `7.792` tokens/word | Poor cold-start baseline (severe byte-level fragmentation) |
| **`meta-llama/Llama-3.2-3B`** | `3.753` tokens/word | Medium baseline (matra-splitting `\p{L}+` regex bottleneck) |
| **`google/gemma-3-1b-pt`** | `2.216` tokens/word | Good baseline (already strong native Devanagari coverage) |

<p align="center">
  <img src="results/01_tokenizer_audit/step0_baseline_fertility_ne.png" alt="Baseline Nepali Devanagari Fertility Across Open-Weight SLMs" width="48%" />
  <img src="results/02_script_fertility/four_script_fertility.png" alt="4-Script Fertility Comparison on FLORES+ Nepali" width="48%" />
</p>

---

## Repository Layout

```text
nepali-slm-script-vs-tokenizer/
├── src/                         # Core Python toolkit & training/evaluation pipelines
│   ├── romanizer.py             # 4-script Nepali romanizer (rom-lossless, rom-std, NaturalRomanizer)
│   ├── train_modal.py           # A100 CPT + differential-LR SFT training harness
│   ├── eval_and_audit_modal.py  # Integrity, forced-timing, full NeCCo & causal homograph audit suite
│   └── build_blind_eval_data.py # Blind 720-item human-evaluation dataset packer
├── notebooks/                   # Linear, end-to-end execution notebooks (01 → 08)
│   ├── 01_tokenizer_audit.ipynb
│   ├── 02_tokenizer_split_inspector.ipynb
│   ├── 03_romanization_and_calibration.ipynb
│   ├── 04_parallel_data_pipeline.ipynb
│   ├── 05_modal_training_launcher.ipynb
│   ├── 06_colab_training_runner.ipynb
│   ├── 07_ablations_probes_and_stats.ipynb
│   └── 08_tokenizer_integrity_and_audits.ipynb
├── tokenizers/                  # All 4 trained +8k Nepali tokenizers (zero-overlap verified)
├── data/                        # Empirical rom-nat lexicon (3,509 words) & 30-family Homograph Probe
├── results/                     # Structured audited findings & item-level prediction logs
│   ├── VERIFICATION_DOSSIER.md  # Complete numerical & methodological dossier
│   ├── 01_tokenizer_audit/      # Multi-script (ne, hi, bn, ta) fertility, exposure & integrity checks
│   ├── 02_script_fertility/     # FLORES+ 4-script fertility data & plots
│   ├── 03_training_matrix/      # Master 3×6 tables, forced timing/VRAM, and 33 canonical run JSONs
│   ├── 04_benchmarks_and_probes/# Full 1,292 NeCCo, 298 human-rom, Homograph & frozen causal audits
│   ├── 05_statistical_analysis/ # Paired bootstrap CIs, exact McNemar + Holm tests, item predictions
│   └── archive_pre_tokenizer_fix/ # Superseded pre-fix Llama artifacts retained for audit traceability
├── annotation_app/              # Production Blind Human Evaluation Studio (Vercel + Neon / SQLite)
├── docs/                        # ANNOTATOR_GUIDE.md, RESEARCH_LOG.md, and references.bib
├── configs/                     # SHA-256 artifact integrity manifest
└── experiment_config.json       # Locked experimental protocol & hyperparameters
```

---

## Key Verified Results

### 1. Controlled `Llama-3.2-3B` Matrix (`7.5M` Nepali Words CPT + `2k` Native Aya SFT)

| Condition | CPT Steps | Post-CPT BPB | Post-SFT BPB | Belebele (900) | Full NeCCo Text / **Rot-Letter** (1,292) | Eng ARC (400) | Free Gen p50 / Mean | Free Peak KV |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`C2` Base Devanagari** | 853 | **0.4628** | **0.5184** | **31.78%** | 29.49% / **44.74%** | 49.00% | 5.17s / 6.97s | 76.89 MB |
| **`C3` Repaired `+8k` Dev** | 419 | 0.5382 | 0.5799 | 31.44% | 29.57% / 38.00% | **50.75%** | **1.88s / 2.90s** | **41.67 MB** |
| **Ablation: Naive `+8k` (`\p{L}+`)** | 736 | 0.4924 | 0.5374 | 31.11% | 28.33% / 44.12% | 50.00% | 2.82s / 4.49s | 66.39 MB |
| **`C5` Clean Romanized (`rom-std`)** | 661 | 0.5091 | 0.5833 | 30.00% | **30.19%** / 39.40% | 48.00% | 4.08s / 5.62s | 61.58 MB |
| **`C6` Informal Romanized (`rom-nat`)** | 640 | 0.5834 | 0.6585 | 30.33% | 30.03% / 38.08% | 50.00% | 4.62s / 5.92s | 58.95 MB |

- **Scoring-format sensitivity & Holm-significant Devanagari wins (`n = 1,292` NeCCo):** Switching from direct answer-text scoring (`28–30%`) to 4-way rotated A/B/C/D letter scoring lifts Llama far above chance (`38.0%–44.7%`), where native Devanagari `C2` (`44.74%`) and `Naive +8k` (`44.12%`) beat Romanized `C5` (`39.40%`, `Holm p ≤ 0.0048`) and `C6` (`38.08%`, `Holm p = 0.00008`).
- **Fixed-word update-step trade-off:** Because `C3` cuts Devanagari token length by `2.1×`, fixed `7.5M`-word CPT provides `419` updates vs. `853` for `C2` and `736` for `Naive +8k`, explaining `C3`'s trade-off between faster decoding and lower short-budget BPB / rotated NeCCo.

### 2. Forced Identical-Answer Latency, Actual KV Cache & Clean Peak VRAM (A100-40GB, `n = 20`)

| Merged `bf16` Model | Mean In / Out Toks | p50 Total Lat | p95 Total Lat | Mean Decode | Mean / Peak Actual KV | Clean Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`C2` Base Devanagari** | 258.5 / 14.5 | 275.1 ms | 795.7 ms | 330.1 ms | 29.75 / 51.19 MB | 6,993 MB |
| **Ablation: Naive `+8k`** | 223.1 / 12.2 | 254.0 ms (−7.7%) | 682.1 ms (−14.3%) | 278.0 ms | 25.63 / 44.62 MB | 7,074 MB |
| **`C5` Clean Romanized** | 195.9 / 10.8 | 180.2 ms (−34.5%) | 663.3 ms (−16.6%) | 249.8 ms | 22.51 / 39.16 MB | 6,968 MB |
| **`C3` Repaired `+8k` Dev** | **124.3 / 8.0** | **161.2 ms (−41.4%)** | **376.5 ms (−52.7%)** | **170.1 ms (−48.5%)** | **14.37 / 22.42 MB (−52% / −56%)** | **7,046 MB (+53 MB)** |

### 3. Cross-Architecture Reversal, Informal Spelling Tax & Causal Homograph Test

- **Architecture crossover:** On **`gemma-3-1b-pt`** (`2.22` tpw), native Devanagari (`C2/C3`) outperforms all Romanizations across BPB, Belebele, batch-calibrated news F1 (`C3 = 0.5346` vs. `C5 = 0.3580`), latency, and KV cache. On cold-start **`SmolLM2-1.7B`** (`7.79` tpw), `7.5M`-word `C3` shrinks Peak KV (`260.8 → 79.7 MB`) yet suffers `60%` repetition loops (`7.27s` median vs. `3.03s` / `10%` loops for `C5`).
- **Universal informal spelling tax:** Moving from clean `rom-std` (`C5`) to empirically calibrated `rom-nat` (`C6`) adds `+0.074` to `+0.084` CPT BPB across all three families. Clean-trained `C5` degrades `+0.300` BPB when tested on `rom-nat`, while `C6` stays balanced across both (`0.653 / 0.659` BPB).
- **Frozen-model causal homograph isolation (`n = 90` strong-context items):** Swapping **only the target word** inside identical Devanagari context to `rom-std` on frozen `C2` drops collision accuracy from `81.67% → 65.00%` (`−16.67 pp`, identical to `"____"` blank masking at `65.00%`) vs. `−3.33 pp` on non-colliding controls (`+13.33 pp` collision-specific drop, `95% CI [0.00, +25.00]`).

> See [results/VERIFICATION_DOSSIER.md](results/VERIFICATION_DOSSIER.md) for full tables, statistical CIs, and pre-submission audit details.

---

## Quick Start

### 1. Load Any Trained Adapter from Hugging Face Hub

All **`21` final PEFT + resized-embedding adapters** (`~35 GB` — covering `100%` of the `3 × 6` controlled matrix across Llama-3.2-3B [`8`], Gemma-3-1B [`6`], and SmolLM2-1.7B [`7`], including the `15M` pilot and both Llama ablations) plus all `4` trained `+8k` tokenizers are hosted at **[newpane/nepali-slm-script-vs-tokenizer](https://huggingface.co/newpane/nepali-slm-script-vs-tokenizer)**:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

repo_id = "newpane/nepali-slm-script-vs-tokenizer"
subfolder = "llama-3.2-3b/c3_repaired_8k_FIXED_v2"  # or c2_dev_orig, c5_rom_std, etc.

tok = AutoTokenizer.from_pretrained(repo_id, subfolder=subfolder, use_fast=True)
base = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.2-3B", torch_dtype=torch.bfloat16, device_map="auto"
)
if len(tok) > base.get_input_embeddings().weight.shape[0]:
    base.resize_token_embeddings(len(tok), pad_to_multiple_of=64, mean_resizing=False)
model = PeftModel.from_pretrained(base, repo_id, subfolder=subfolder)
```

### 2. Use the 4-Script Nepali Romanizer

```python
from src.romanizer import to_rom_lossless, from_rom_lossless, to_rom_std, NaturalRomanizer

text = "नेपालका विभिन्न समूह र समुदायबीच एकता छ।"
slp1 = to_rom_lossless(text)                      # 100% bijective round-trip
assert from_rom_lossless(slp1) == text

std = to_rom_std(text)                            # Clean phonetic ASCII
nat = NaturalRomanizer.load("data/rom_nat_calibration.json").convert(text, seed=42)
```

### 3. Run the Blind Human Evaluation Studio Locally

- **Live deployment (Vercel + Neon Postgres):** [https://nepali-slm-blind-eval.vercel.app](https://nepali-slm-blind-eval.vercel.app)
- **Local SQLite mode (zero setup):**
  ```bash
  cd annotation_app
  python3 local_server.py
  # Opens at http://localhost:8765/
  ```

The studio implements an **Any-N adaptive passage queue** with per-rater Resume Codes (`NAME-XXXX`), per-rater card shuffling, 30-minute live claim leases, Anchor Passage IRR prioritization, and a 40-passage Coordinator coverage heatmap. *(The private blinding key `answer_key_PRIVATE.json` is excluded from this repository until human evaluation concludes.)*

---

## References & License

- **Verified BibTeX:** [docs/references.bib](docs/references.bib)
- **Code & Toolkit License:** [MIT License](LICENSE). Model adapters inherit the licenses of their respective base models (`Llama 3.2 Community License`, `Gemma Terms of Use`, and `Apache 2.0` for `SmolLM2`).
