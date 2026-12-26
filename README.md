# Fix the Script or Fix the Tokenizer?
### Separating Token Fertility from Script Ambiguity in Small Language Model Adaptation (A Controlled Three-System Study on Nepali)

> **Core Finding:** *Under a fixed Nepali word budget (`7.5M` words + `2k` native Nepali SFT), shorter token sequences consistently reduce KV-cache use, while response latency, generation stability, and downstream answer quality depend jointly on model architecture, fixed-word gradient update budget, and evaluation task.*

[![Live Blind Evaluation App](https://img.shields.io/badge/Blind%20Human%20Eval-Live%20on%20Vercel-254EDB?style=flat-square)](https://nepali-slm-blind-eval.vercel.app)
[![Hugging Face Models](https://img.shields.io/badge/Models-Hugging%20Face%20Hub-FFD21E?style=flat-square&logo=huggingface&logoColor=000)](https://huggingface.co/newpane/nepali-slm-script-vs-tokenizer)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-15803D?style=flat-square)](LICENSE)

This repository organizes **all code, trained `+8k` tokenizers, romanization & calibration resources, experimental findings, item-level prediction logs, post-audit verification suites, and the live Blind Human Evaluation Studio** for our controlled Nepali SLM study across three open-weight model families spanning the Devanagari fertility spectrum:

- **Poor baseline Devanagari (`7.792` tpw):** `HuggingFaceTB/SmolLM2-1.7B`
- **Medium baseline Devanagari (`3.753` tpw):** `meta-llama/Llama-3.2-3B`
- **Good baseline Devanagari (`2.216` tpw):** `google/gemma-3-1b-pt`

**Trained Model Checkpoints (12 final PEFT + resized-embedding adapters, ~23 GB):** Hosted on Hugging Face Hub at **[newpane/nepali-slm-script-vs-tokenizer](https://huggingface.co/newpane/nepali-slm-script-vs-tokenizer)**.

---

## Repository Structure

| Path | Contents |
| :--- | :--- |
| **`src/`** | Core Python implementation: 4-script Nepali romanizer (`romanizer.py`), Modal A100 training & Phase 4B fix/audit pipelines (`modal_train.py`, `modal_phase4b_fix.py`), and blind evaluation builder (`build_blind_eval_data.py`). |
| **`notebooks/`** | Complete reproducible Colab/Jupyter notebooks from Phase 0 tokenizer diagnostics through Phase 4B independent-audit verification (`8` notebooks, cleaned for GitHub rendering). |
| **`tokenizers/`** | All `4` final trained `+8k` Nepali tokenizers (`~35 MB` total), including the zero-overlap `FIXED_v2` Llama-3.2-3B repaired and naive tokenizers (`BOS=128000`, `EOS=128001`, `0` special-token collisions). |
| **`data/`** | Empirically calibrated informal Romanized Nepali dictionary (`rom_nat_calibration.json`, `3,509` words fitted from `26,065` pairs), data pipeline reports, and the `30`-family (`180`-item) Homograph & Context Probe (`homograph_probe_dataset.jsonl`). |
| **`results/`** | Complete experimental archive & [VERIFICATION_DOSSIER.md](results/VERIFICATION_DOSSIER.md):<br>• `01_tokenizer_audit/` — 6-SLM × 4-script (`ne, hi, bn, ta`) fertility audit & figures<br>• `02_four_script_fertility/` — FLORES+ 4-script fertility CSV & figure<br>• `03_main_3x6_matrix/` — 18 main runs + 12 Base `c0` + 15M pilot JSONs, budget, convergence, tail latency, script compliance<br>• `04_probes_ablations_stats/` — token exposure counts, `c5 ↔ c6` cross-script eval, homograph probe predictions & CIs, batch-calibrated Cls F1, `c4` decode audit<br>• `05_phase4b_llama_fix_and_audits/` — 7/7 tokenizer integrity audit, clean `Llama c3 FIXED_v2` & `Naive +8k FIXED_v2` runs + item-level predictions, forced identical-answer timing & clean Peak VRAM, full `1,292`-item rotated NeCCo + `298` human-typed Romanized vectors, frozen-model causal homograph audit, and `41` exact McNemar + Holm-adjusted paired tests. |
| **`annotation_app/`** | Production **Nepali Blind Eval Studio** (live at [nepali-slm-blind-eval.vercel.app](https://nepali-slm-blind-eval.vercel.app)): zero-collision **Any-N adaptive passage queue**, personal Resume Codes, 40-passage Coordinator coverage heatmap, Neon Postgres Vercel API + local SQLite server (`local_server.py`), and `720` blinded outputs (`answer_key_PRIVATE.json` strictly excluded). |
| **`docs/`** | Native Nepali [ANNOTATOR_GUIDE.md](docs/ANNOTATOR_GUIDE.md), chronological [RESEARCH_LOG.md](docs/RESEARCH_LOG.md), and verified BibTeX ([verified_2026_citations.bib](docs/verified_2026_citations.bib)). |
| **`configs/` & `experiment_config.json`** | Locked hyperparameters, dataset provenance, and SHA-256 integrity manifest (`artifact_manifest_sha256.json`). |

---

## Headline Verified Findings

### 1. Clean Llama-3.2-3B Comparison (`7.5M` Nepali Words CPT + `2k` Native Aya SFT, Seed `42`)

After identifying and fixing a 256-special-token ID collision in the original Llama-3.2-3B `c3` tokenizer (`FIXED_v2`: `7/7` integrity checks passed, `0` special-token hits across `12.65M` Nepali CPT tokens):

| Condition | CPT Steps | Post-CPT BPB | Post-SFT BPB | Belebele (900) | Full NeCCo Text / **Rot-Letter** (1,292) | Eng ARC (400) | Free Gen p50 / Mean Lat | Free Peak KV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `c2_dev_orig` (base Dev) | 853 | 0.4628 | 0.5184 | 31.78% | 29.49% / **44.74%** | 49.00% | 5.17s / 6.97s | 76.89 MB |
| **`c3_FIXED_v2`** (repaired +8k) | **419** | **0.5382** | **0.5799** | **31.44%** | **29.57% / 38.00%** | **50.75%** | **1.88s / 2.90s** | **41.67 MB** |
| **`naive_8k_FIXED_v2`** (`\p{L}+` +8k) | **736** | **0.4924** | **0.5374** | **31.11%** | **28.33% / 44.12%** | **50.00%** | **2.82s / 4.49s** | **66.39 MB** |
| `c5_rom_std` (clean Romanized) | 661 | 0.5091 | 0.5833 | 30.00% | 30.19% / 39.40% | 48.00% | 4.08s / 5.62s | 61.58 MB |
| `c6_rom_nat` (informal Romanized) | 640 | 0.5834 | 0.6585 | 30.33% | 30.03% / 38.08% | 50.00% | 4.62s / 5.92s | 58.95 MB |

- **Scoring-format sensitivity & Holm-significant Devanagari lead on Full NeCCo (`n=1,292`):** Switching from answer-text scoring (`28–30%`) to 4-way rotated A/B/C/D letter scoring raises Llama to `38.0%–44.7%`, where native Devanagari `c2` (`44.74%`) and `naive_8k` (`44.12%`) significantly outperform `c5` (`39.40%`, `Holm p ≤ 0.0048`) and `c6` (`38.08%`, `Holm p = 0.00008`).
- **Fixed-word update-step budget trade-off:** Because `c3_FIXED_v2` compresses Devanagari `2.1×`, fixed `7.5M`-word CPT gives `c3` only `419` updates vs. `853` for `c2` and `736` for `naive_8k`, trading off short-budget rotated NeCCo (`38.00%`) and BPB (`0.5382`) for major inference speed and KV-cache wins.

### 2. Forced Identical-Answer Timing, Actual KV Bytes & Clean Peak VRAM (A100-40GB, `n=20`)

| Llama-3.2-3B (Merged `bf16`) | Mean In / Out Toks | p50 Total Lat | p95 Total Lat | Mean Decode | Mean / Peak Actual KV | Clean Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|
| `c2_dev_orig` | 258.5 / 14.5 | 275.1 ms | 795.7 ms | 330.1 ms | 29.75 / 51.19 MB | 6,993.2 MB |
| `naive_8k_FIXED` | 223.1 / 12.2 | 254.0 ms (−7.7%) | 682.1 ms (−14.3%) | 278.0 ms | 25.63 / 44.62 MB | 7,073.6 MB |
| `c5_rom_std` | 195.9 / 10.8 | 180.2 ms (−34.5%) | 663.3 ms (−16.6%) | 249.8 ms | 22.51 / 39.16 MB | 6,967.6 MB |
| **`c3_repaired_FIXED`** | **124.3 / 8.0** | **161.2 ms (−41.4%)** | **376.5 ms (−52.7%)** | **170.1 ms (−48.5%)** | **14.37 / 22.42 MB (−52% / −56%)** | **7,046.2 MB (+53 MB)** |

### 3. Cross-Architecture Reversal & Causal Homograph Isolation

- **Architecture crossover:** On `gemma-3-1b-pt` (`2.22` base tpw), native Devanagari (`c2/c3`) beats all Romanizations across BPB, Belebele, batch-calibrated Cls (`c3 = 0.5346` vs `c5 = 0.3580`), latency, and KV cache. On cold-start `SmolLM2-1.7B` (`7.79` base tpw), `7.5M`-word `c3` cuts Peak KV (`260.8 → 79.7 MB`) but suffers `60%` repetition loops (`7.27s` median vs `3.03s` / `10%` loops for `c5_rom_std`).
- **Universal informal spelling tax (`c5 → c6`):** Empirically calibrated informal Romanization incurs `+0.074` to `+0.084` CPT BPB across all 3 families; `c5` collapses `+0.300` BPB when tested on `rom-nat`, while `c6` stays robust across both (`0.653 / 0.659` BPB).
- **Frozen-model causal homograph test (`n=90` strong-context items):** Swapping **only the target word** inside identical Devanagari context to `rom-std` on frozen `c2_dev_orig` drops collision accuracy from `81.67% → 65.00%` (`−16.67 pp`, identical to blank `"____"` masking at `65.00%`) versus only `−3.33 pp` on non-colliding controls (`+13.33 pp` extra collision-specific drop, `95% CI [0.00, +25.00]`).

---

## Running the Blind Human Evaluation Studio

- **Production deployment:** [https://nepali-slm-blind-eval.vercel.app](https://nepali-slm-blind-eval.vercel.app) (Vercel + Neon Postgres)
- **Local development (SQLite, zero cloud setup):**
  ```bash
  cd annotation_app
  python3 local_server.py
  # Opens at http://localhost:8765/
  ```
- **Adaptive Any-N Queue:** Volunteers enter their name, receive a personal Resume Code (`NAME-XXXX`), and evaluate one 3-minute passage (`18` shuffled blind replies covering all `3×6` conditions) at a time. The scheduler prioritizes Anchor Passages for Krippendorff's α overlap first and then balances coverage across all `40` passages with 30-minute soft leases to avoid live collisions.

---

## Hosted Model Checkpoints on Hugging Face Hub

All **`12` final post-CPT + SFT adapter checkpoints** (`~23 GB` total — covering Llama-3.2-3B `c2`, clean `c3_repaired_8k_FIXED_v2`, `c4`, `c5`, `c6`, clean `ablation_naive_8k_FIXED_v2`, `ablation_rom_std_sft_only`, Gemma-3-1B `c4/c5/c6`, and SmolLM2-1.7B `c2/c4`) plus all `4` verified `+8k` tokenizers are live at:

- **Hugging Face Model Repo:** [https://huggingface.co/newpane/nepali-slm-script-vs-tokenizer](https://huggingface.co/newpane/nepali-slm-script-vs-tokenizer)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

repo_id = "newpane/nepali-slm-script-vs-tokenizer"
subfolder = "llama-3.2-3b/c3_repaired_8k_FIXED_v2"

tok = AutoTokenizer.from_pretrained(repo_id, subfolder=subfolder, use_fast=True)
base = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-3B", torch_dtype=torch.bfloat16, device_map="auto")
base.resize_token_embeddings(len(tok), pad_to_multiple_of=64, mean_resizing=False)
model = PeftModel.from_pretrained(base, repo_id, subfolder=subfolder)
```

For complete numerical tables, statistical CIs, and point-by-point audit responses, see [results/VERIFICATION_DOSSIER.md](results/VERIFICATION_DOSSIER.md).
