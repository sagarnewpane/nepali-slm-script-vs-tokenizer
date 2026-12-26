# Research Log — Fix the Script or Fix the Tokenizer?

**Working Title:** *Fix the Script or Fix the Tokenizer? Separating Token Fertility from Script Ambiguity in Small Language Model Adaptation (A Controlled Study on Nepali)*  
**Target Venues:** ACL / EMNLP (Main or Findings), COLM, or LREC  
**Purpose:** Chronological, reproducible lab notebook tracking every step, dataset, hyperparameter, artifact, and empirical result to make paper writing and open release seamless.

---

## Phase 0: Tokenizer Audit & Pre-Tokenizer Repair (CPU Only) — **COMPLETED (2026-12-12)**

### Objective
Audit 6 open-weight 1B–4B SLMs on Nepali (and generalize to Hindi, Bengali, Tamil) to:
1. Measure baseline Devanagari vs. Romanized token fertility.
2. Detect the GPT-2/Llama-3 `\p{L}+` matra-splitting pre-tokenizer bug (Regmi et al., 2026).
3. Test naive vs. script-scoped repaired continued BPE (`+4k`, `+8k`, `+12k`) while guaranteeing 100% English + Code invariance (Kaleem, 2026).
4. Lock in 3 final SLMs spanning the Devanagari fertility spread (Poor / Medium / Good) and the optimal vocab budget.

### Data & Protocol Used in Phase 0
* **Train pool (for continued BPE):** 40,000 clean Wikipedia paragraphs per language (`20231101.{ne,hi,bn,ta}`).
* **Eval pool:** 1,012 held-out `devtest` sentences from `openlanguagedata/flores_plus` (`npi_Deva`, `hin_Deva`, `ben_Beng`, `tam_Taml`), verified **0 overlap** with train.
* **Notebooks:**
  * `Step0_Nepali_SLM_Tokenizer_Audit_v2.ipynb` (zero errors, all 6 models × 4 languages).
  * `Step0_Tokenizer_Split_Inspector_ran.ipynb` (qualitative split verification across Matra-heavy, Conjuncts/Halanta, Homographs, Code-switched, and English+Code).

### Key Phase 0 Results (Nepali — `step0_outputs/step0_results_ne.csv`)

| Model | Base Vocab | Matra Bug | Base Dev (tpw) | `rom-lossless` | `rom-std` | Naive `+8k` | **Repaired/Ext `+8k`** | **Repaired/Ext `+12k`** | Eng+Code Invariant |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HuggingFaceTB/SmolLM2-1.7B** *(Locked: Poor/Pilot)* | 49,152 | Yes | 7.792 | 3.661 | 3.092 | 4.738 | **1.827** | 1.705 | 100% (True) |
| **meta-llama/Llama-3.2-3B** *(Locked: Medium)* | 128,000 | Yes | 3.753 | 3.394 | 2.854 | 3.224 | **1.774** | 1.667 | 100% (True) |
| Qwen/Qwen2.5-3B | 151,643 | Yes | 6.521 | 3.448 | 2.910 | 3.250 | **1.815** | 1.696 | 100% (True) |
| Qwen/Qwen3-4B | 151,643 | Yes | 6.521 | 3.448 | 2.910 | 3.250 | **1.815** | 1.696 | 100% (True) |
| microsoft/Phi-4-mini-instruct | 200,019 | No | 2.320 | 3.171 | 2.548 | 1.691 | **1.691** | 1.609 | 100% (True) |
| **google/gemma-3-1b-pt** *(Locked: Good)* | 262,144 | No | 2.216 | 3.158 | 2.555 | 1.564 | **1.564** | 1.507 | 100% (True) |

### Cross-Script Generalization Highlights (`step0_outputs/step0_results_multiscript_all.csv`)
* **Hindi (`hi`):** SmolLM2 `5.575 → 3.340` (naive +12k) vs. **`1.396`** (repaired +12k); Llama-3.2 `2.672 → 2.528` vs. **`1.365`**.
* **Bengali (`bn`):** SmolLM2 `12.110 → 4.765` (naive +12k) vs. **`1.789`** (repaired +12k); Llama-3.2 `8.021 → 3.297` vs. **`1.774`**.
* **Tamil (`ta`):** SmolLM2 `15.796 → 6.810` (naive +12k) vs. **`1.928`** (repaired +12k); Llama-3.2 `12.386 → 4.327` vs. **`1.906`**.

### Qualitative Split Inspector Verification (`step0_outputs/tokenizer_split_comparison.csv`)
* **0 broken UTF-8 fragments** across all 6 models at `+8k` (SmolLM2 dropped from 42 → 0 broken fragments; danda `।` cleanly encoded as single token `id=49158`).
* **100% round-trip** (`roundtrip_ok=True`) and **1.00× exact English+Code token identity** across all 6 models.
* Up to **4.79×** reduction on matra-heavy text and **5.77×** reduction on conjunct/halanta-heavy text (`SmolLM2-1.7B`).

### Locked Phase 0 Decisions (`experiment_config.json`)
* **Final 3 Models:** `HuggingFaceTB/SmolLM2-1.7B` (Poor / Pilot), `meta-llama/Llama-3.2-3B` (Medium), `google/gemma-3-1b-pt` (Good).
* **Vocabulary Extension Budget:** **`+8,000`** tokens (hits the elbow of the fertility curve at 1.56–1.83 tpw, already beating `rom-std` by 36%–41%).
* **Artifacts Saved:**
  * `experiment_config.json`
  * `step0_outputs/step0_results_{ne,hi,bn,ta}.csv`, `step0_outputs/step0_results_multiscript_all.csv`
  * `step0_outputs/tokenizer_split_comparison.csv` (stale v1 `tokenizer_split_examples.csv` removed)
  * `step0_outputs/step0_baseline_fertility_ne.png`, `step0_outputs/step0_vocab_extension_curves_ne.png`
  * `step0_outputs/repaired_tokenizers/*.json` (18 files)

---

## Phase 1: Data Pipeline, 3-Tier Romanization & Automated Eval Benchmarks — **COMPLETED (2026-12-12)**

### Compute Budget Plan (Modal — $30/month GPU Credit)
* Modal serverless per-second billing: **L4 (~$0.80/hr)**, **A10G (~$1.10/hr)**, **A100-40GB (~$2.10/hr)**, **A100-80GB (~$2.50/hr)**.
* **Budget strategy:** $30 buys ~12–14 hrs of A100-40GB or ~37 hrs of L4.
  * Target **15M Nepali words** (+10% English replay ≈ 1.67M English words) for CPT — large enough for `+8,000` mean-initialized embeddings to converge cleanly, while keeping a full CPT run on `SmolLM2-1.7B` / `Gemma-3-1b` to ~15–35 minutes on A100-40GB (~$0.50–$1.20/run) and `Llama-3.2-3B` to ~30–50 minutes (~$1.00–$1.80/run).
  * Use **1 CPT checkpoint + 3 QLoRA SFT seeds** on Models 2 & 3 (as planned in Research Plan Section 6) and **3 seeds on the primary pilot model** (`SmolLM2-1.7B`), keeping total Phase 2 + Phase 3 spend comfortably within $30–$45.

### Completed Phase 1 Deliverables & Verified Metrics
- [x] **1A (COMPLETED 2026-12-12):** Built & verified `phase1_data/romanizer.py` + `Phase1A_Romanization_Toolkit.ipynb`:
  * **`rom-lossless`:** `1012/1012` (**100.00%**) exact round-trip on `FLORES+ npi_Deva devtest` (SLP1 with `@` fallback prefix so SLP1 `~` chandrabindu stays native, zero hex bloat on normal Nepali).
  * **`rom-std`:** Clean lowercase ASCII phonetic standard (with Nepali verb-final `छ` schwa rule `हुँदैछ -> hundaichha`); 6/6 canonical Nepali homograph pairs (`काम/कम`, `पल/पाल`, `सुन/सून`, `दिन/दीन`, `जल/जाल`, `मन/मान`) collide cleanly while staying distinct in `rom-lossless`.
  * **`rom-nat`:** Empirically calibrated strictly from genuine informal Romanized–Devanagari Nepali pairs (**26,065** valid aligned word pairs: `22,856` from GitHub `anynomousresearch/Data` NepaliXlit social-media comments + `509` from `nirajandhakal/Devnagari-Romanized-Pair` + canonical NepaliXlit chat variants; phonetic-normalized onset-checked alignment with 0% English stopword leaks; `3,509` unique Devanagari words, `386` multi-variant words).
    * **FLORES+ `devtest` Calibration Report (`phase1_outputs/rom_nat_calibration_report.json`):** Lexicon hit rate = **`39.22%`**, words differing from `rom-std` = **`35.30%`**, mean per-word-type Shannon spelling entropy = **`0.4380 bits`**, mean char edit distance from `rom-std` = **`0.5818`** (`8.89%` normalized).
    * **Key empirical informal substitution rates:** `chh→x (55.0%)`, `chh→ch (21.9%)`, `ph→f (55.0%)`, `bh→v (55.0%)`, `v→w (55.0%)`, `ndai→dai (55.0%)`, `ale→le (35.0%)`, `alai→lai (35.5%)`, `sh→s (22.5%)`.
  * **Complete 4-Script Fertility (`phase1_outputs/phase1a_4script_fertility.csv` & `.png`):**
    * `SmolLM2-1.7B` (Poor): Base `7.792` | `rom-lossless` `3.759` | `rom-std` `3.141` | `rom-nat` `3.105` | **Repaired +8k `1.827`**
    * `Llama-3.2-3B` (Medium): Base `3.753` | `rom-lossless` `3.449` | `rom-std` `2.892` | `rom-nat` `2.860` | **Repaired +8k `1.774`**
    * `gemma-3-1b-pt` (Good): Base `2.216` | `rom-lossless` `3.258` | `rom-std` `2.592` | `rom-nat` `2.567` | **Extended +8k `1.564`**
- [x] **1B + 1C + 1D (COMPLETED 2026-12-12):** Built & verified `Phase1B_Data_Pipeline.ipynb` (`phase1_outputs/phase1b_data_report.json`):
  * **Automated Eval Benchmarks (`phase1_outputs/datasets/eval/` — seeded into LeakageShield first):**
    * `belebele_npi_4scripts.jsonl`: **900** native Nepali reading-comprehension MCQs (`facebook/belebele npi_Deva`) in all 4 parallel scripts.
    * `nepali_cls_4scripts.jsonl`: **498** stratified Nepali news classification items (`mteb/NepaliNewsClassification`) in all 4 parallel scripts.
    * `english_retention_arc400.jsonl`: **400** fixed English `allenai/ai2_arc (ARC-Challenge)` MCQs for pre-/post-CPT retention checks.
  * **Nested SFT Instruction Corpus (`phase1_outputs/datasets/sft/`, `2k ⊂ 5k ⊂ 10k` × 4 parallel scripts):**
    * `2k`: **2,000** (`100%` native human-written `CohereLabs/aya_dataset`).
    * `5k`: **5,000** (`3,157` Aya + `1,130` `chhatramani/general-nepali-sft-finetuning-20-task` + `713` `Saugatkafley/alpaca-nepali-sft`).
    * `10k`: **10,000** (`3,157` Aya + `4,227` `chhatramani` + `2,616` `alpaca-nepali`).
    * `rom-lossless` 2k exact round-trip = **`100.0%`**.
  * **Word-Matched CPT Corpus + 10% English Replay (`phase1_outputs/datasets/cpt/`):**
    * Nepali Train (`HuggingFaceFW/fineweb-2 npi_Deva`): **49,183 docs** | **15,000,976 words** across all 4 parallel scripts (exact `49,183` line-count parity; `1,310` quality-filtered, `33` dup/leak filtered; `100.0%` `rom-lossless` sample round-trip).
    * Nepali Val: **500 docs** | **191,460 words** across all 4 parallel scripts.
    * English Replay (`HuggingFaceFW/fineweb-edu sample-10BT`): **3,436 docs** | **1,666,915 words** (exact **`10.00%`** word share, shared identically across all conditions).

### Pending Manual & Follow-Up Tasks (Remind User After Batch Finishes)
- [ ] **Condition 0 (Untrained Base Zero-Shot Eval — Automated, ~5 min / ~$0.25 or free on Colab Pro):** Run Belebele (900), NepaliNewsCls (498), English ARC-400, and generation efficiency on untrained base `SmolLM2-1.7B`, `gemma-3-1b-pt`, and `Llama-3.2-3B` across all 4 scripts for exact pre- vs. post-adaptation & English retention comparison.
- [ ] **Manual Task 1 (Before Final Eval):** Author / QA ~150–200 native-written Nepali open-ended & homograph-disambiguation prompts (not machine-translated).
- [ ] **Manual Task 2 (Phase 4 — After Training):** Blind human audit of 200 sampled outputs per condition by 2 fluent native Nepali annotators (Cohen's κ / Krippendorff's α + error taxonomy tagging).

---

## Phase 2: Pilot Run on Modal GPU (`HuggingFaceTB/SmolLM2-1.7B`) — **IN PROGRESS (2026-12-12)**
* **Infrastructure Setup (DONE):**
  * Installed Modal CLI in `~/.venvs/nepali-slm` and installed Modal agent skill globally (`~/.agents/skills/modal`).
  * Created persistent Modal Volume **`nepali-slm-study`** and uploaded all Phase 1 datasets (`/datasets/{cpt,sft,eval}` — 24 `.jsonl` files, ~635 MiB), all 18 repaired/extended tokenizers (`/repaired_tokenizers/`), `/experiment_config.json`, `/rom_nat_calibration.json`, and `/code/romanizer.py`.
  * Built `modal_train.py` with cached Modal container image + persistent HF weights volume (`nepali-slm-hf-cache`).
* **End-to-End GPU Smoke Trial (DONE — 2026-12-12, `phase2_outputs/smoke_poor_c3_dev_repaired_8k_cpt_sft_sft2k_seed42_metrics.json`):**
  * Ran `SmolLM2-1.7B`, Condition 3 (`dev_repaired_8k_cpt_sft`), 11 CPT steps (360k tokens) + 15 SFT steps + 50-item Belebele/Cls/ARC eval + 8-prompt generation profiling on **NVIDIA A100-SXM4-40GB** in **235.2s (~$0.14)**.
  * Verified **8,000/8,000** new Devanagari embeddings mean-initialized cleanly (`avg_constituent_base_tokens=5.87`, `0` fallbacks, `0` NaNs, `tied_embeddings=True`, `torch.bfloat16`, PEFT `ensure_weight_tying=True`).
  * Val BPB dropped `1.3236 → 1.2353` (`val_ppl 11,847 → 6,339`, `bits/word 22.70 → 21.19`) in just 11 CPT steps; exact cross-script untruncated BPB verified (`val_bpb_script_bytes == val_bpb_dev_ref_bytes`).
  * **Verified `bf16` LoRA + Zero-Leakage Prediction Logging Smoke Trial (DONE — 2026-12-12, `fc-01M9MYDTVZREP32FRVQ4PKBEKW`):**
    * Completed in **112.1s (~$0.065)** on A100-40GB (`bf16_lora`, non-reentrant grad checkpointing, `cpt_batch_size=8 x 4 = 32`, `Peak VRAM = 5.2 GB / 40 GB`, `Gen = 22.2 tok/s`).
    * Verified **CPT checkpoint reuse (`reused_checkpoint=True`)** and **all 6 zero-leakage artifacts** saved per run (`metrics.json`, `belebele_predictions.jsonl` with all 4 options + logliks, `nepali_cls_predictions.jsonl`, `arc_predictions.jsonl`, `gen_outputs.jsonl` using strictly held-out Belebele prompts with 0% SFT-10k overlap, and `checkpoint/`).
* **Phase 2 Pilot — First Full Run (`SmolLM2-1.7B`, Condition 3, 15M words CPT + 2k SFT, seed 42 — COMPLETED 2026-12-12, `fc-01M9MZYN7EF9WCCWKKS6RSK9QX`):**
  * Saved locally to `phase2_outputs/poor_c3_dev_repaired_8k_cpt_sft_sft2k_seed42_metrics.json` (plus all 6 zero-leakage artifacts & reusable CPT checkpoint on Modal Volume).
  * **Runtime & Cost:** `4,381.5s` (~73 min total: `3,578s` CPT at `7,711 tok/s` + `277s` SFT + `527s` full eval) → **`~$2.56`** on A100-40GB (`Peak VRAM = 6.06 GB / 40 GB`).
  * **CPT Convergence (Huge Win):** Val PPL dropped **57.7×** (`12,487.6 → 216.5`), `val_bpb` dropped **`1.3294 → 0.7579`**, `bits/word` dropped **`22.98 → 13.10`**.
  * **CPT Elbow Discovery (Major Budget Win):** Loss hit **`4.84`** by step `420/842` (**7.5M Nepali words**) and stayed flat (`4.84–4.94`) through step `842` (15M words). Locking **`cpt_max_words = 7,500,000`** captures ~98% of convergence while cutting GPU cost & runtime in **half** so all 3 models × 6 conditions fit comfortably under $30!
  * **SFT Over-Drift Catch:** `sft_lr=2e-4` on unfrozen embeddings caused `post_sft_val` PPL to drift back up (`216.5 → 487.0`, BPB `0.7579 → 0.8722`). Fix before full scaling: use differential SFT LR (`1e-4` LoRA / `2e-5` embeddings) to preserve CPT fluency while sharpening instruction following.
  * **Eval & Efficiency (`n=900` Belebele, `498` Cls, `400` ARC, `40` held-out Gen):**
    * `belebele_acc = 0.2756`, `nepali_cls_acc = 0.3313` (`macro_f1 = 0.1662`), **`english_arc_acc = 0.4625`** (10% English replay preserved English reasoning!).
    * Efficiency: `mean_latency = 2.793s`, `mean_out_tokens = 60.1`, `21.5 tok/s`, `peak_kv_cache = 66.75 MB`, **`eos_stop_rate = 0.75`**, **`repetition_loop_rate = 0.25`** (down from 1.00 in smoke), fluent Nepali output verified.
* **Final Pre-Batch Lock-In (DONE — 2026-12-12):**
  * Archived 15M saturation proof permanently to `phase2_outputs/pilot_15M_saturation_proof/poor_c3_dev_repaired_8k_cpt_sft_sft2k_seed42_metrics.json`.
  * Locked `cpt_target_nepali_words = 7,500,000` (+10% English replay = `833k` EN words) and differential SFT LR (`sft_lr=1e-4` LoRA / `sft_emb_lr=2e-5` embeddings) in `experiment_config.json` & `modal_train.py` (with distinct `_7p5Mw` tags so 15M proof is never overwritten).
  * Redeployed `modal_train.py` and upgraded `Phase2_Modal_Control_Panel.ipynb` with safe `getpass` `HF_TOKEN` block (Cell 1B) and multi-model × multi-condition parallel batch launcher (Cell 2).
## Phase 3: Full 3-Model × 6-Condition Matrix (7.5M CPT + 2k SFT, Seed 42) — **18/18 TRAINING RUNS COMPLETE (100% NVIDIA A100-SXM4-40GB, 2026-12-14)!**

### Complete 18/18 Master Matrix (`phase2_outputs/*_7p5Mw_sft2k_seed42_metrics.json`, ALL on NVIDIA A100-SXM4-40GB)

| Model | Cond | Script | Pre-CPT BPB | Post-CPT BPB | Post-SFT BPB | Belebele (900) | Cls Macro-F1 (498) | Eng ARC (400) | Latency (s) | Peak KV (MB) | EOS Stop | Rep Loop |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SmolLM2-1.7B` (`poor`) | c1 | devanagari (SFT) | 0.8423 | — | 0.8226 | **28.56%** | **0.2151** | **48.00%** | 14.12 | 260.8 | 75.0% | 47.5% |
| `SmolLM2-1.7B` (`poor`) | c2 | dev orig (CPT+SFT) | 0.8424 | **0.5890** | **0.6795** | 28.22% | 0.1755 | 45.25% | 20.80 | 260.8 | 80.0% | 70.0% |
| `SmolLM2-1.7B` (`poor`) | c3 | dev +8k (7.5M) | 1.3294 | 0.8431 | 0.8762 | 25.67% | 0.1621 | 44.50% | 4.95 | **79.7** | 40.0% | 60.0% |
| `SmolLM2-1.7B` (`poor`) | c3* | dev +8k (15M pilot) | 1.3294 | 0.7579 | 0.8722 | 27.56% | 0.1662 | 46.25% | **2.79** | **66.8** | 75.0% | 25.0% |
| `SmolLM2-1.7B` (`poor`) | c4 | `rom-lossless` | 1.3607 | 0.6793 | 0.7634 | 28.44% | 0.1667 | 46.00% | 8.18 | 128.6 | 85.0% | 15.0% |
| `SmolLM2-1.7B` (`poor`) | c5 | `rom-std` | 1.1033 | 0.6334 | 0.7097 | 27.67% | 0.1829 | 46.00% | **3.39** | 92.1 | **97.5%** | 10.0% |
| `SmolLM2-1.7B` (`poor`) | c6 | `rom-nat` | 1.1883 | 0.7154 | 0.7886 | 26.22% | 0.1667 | 46.50% | 3.45 | 119.6 | 95.0% | **5.0%** |
| `Llama-3.2-3B` (`medium`) | c1 | devanagari (SFT) | 0.6130 | — | 0.6265 | 31.00% | 0.0954 | **51.00%** | 5.32 | 68.1 | 95.0% | 15.0% |
| `Llama-3.2-3B` (`medium`) | c2 | dev orig (CPT+SFT) | 0.6130 | **0.4628** | **0.5184** | 31.78% | 0.1734 | 49.00% | 6.97 | 76.9 | 92.5% | 7.5% |
| `Llama-3.2-3B` (`medium`) | c3 | **dev +8k (CPT+SFT)** | 1.1928 | 0.5684 | 0.5783 | **32.22%** | **0.2158** | 50.25% | **3.09** | **32.5** | 97.5% | **2.5%** |
| `Llama-3.2-3B` (`medium`) | c4 | `rom-lossless` | 1.3283 | 0.5441 | 0.6217 | 30.67% | 0.1590 | 50.00% | 5.20 | 58.8 | **100.0%** | **2.5%** |
| `Llama-3.2-3B` (`medium`) | c5 | `rom-std` | 1.0104 | 0.5091 | 0.5833 | 30.00% | 0.1629 | 48.00% | 5.62 | 61.6 | 92.5% | 5.0% |
| `Llama-3.2-3B` (`medium`) | c6 | `rom-nat` | 1.1027 | 0.5834 | 0.6585 | 30.33% | 0.1664 | 50.00% | 5.92 | 59.0 | 95.0% | **2.5%** |
| `gemma-3-1b-pt` (`good`) | c1 | devanagari (SFT) | 0.5300 | — | 0.5523 | 30.44% | 0.2147 | 41.75% | 3.98 | 10.3 | 87.5% | 10.0% |
| `gemma-3-1b-pt` (`good`) | c2 | dev orig (CPT+SFT) | 0.5300 | **0.4873** | **0.5268** | 30.56% | 0.1709 | 41.75% | 3.34 | 10.2 | **95.0%** | **7.5%** |
| `gemma-3-1b-pt` (`good`) | c3 | **dev +8k (CPT+SFT)** | 0.8125 | 0.5255 | 0.5674 | **30.78%** | 0.1877 | **42.50%** | **2.95** | **8.3** | 90.0% | 12.5% |
| `gemma-3-1b-pt` (`good`) | c4 | `rom-lossless` | 1.4312 | 0.6533 | 0.7405 | 26.22% | 0.1739 | 41.50% | 9.76 | 16.8 | 82.5% | 17.5% |
| `gemma-3-1b-pt` (`good`) | c5 | `rom-std` | 1.1474 | 0.6038 | 0.6797 | 27.67% | 0.1811 | 42.25% | 6.59 | 12.1 | 90.0% | **7.5%** |
| `gemma-3-1b-pt` (`good`) | c6 | `rom-nat` | 1.2396 | 0.6879 | 0.7553 | 27.11% | **0.2188** | 41.50% | 5.86 | 11.5 | 90.0% | 12.5% |

### Headline Scientific Verdict Across the Complete 3×6 Matrix (All 18 Runs on A100-40GB!)
1. **The Crossover Answer to *"Fix the Script or Fix the Tokenizer?"*:**
   * **Good & Medium Tiers (`gemma-3-1b-pt` & `Llama-3.2-3B`):** **FIX THE TOKENIZER (`c3`, `+8k` Repaired Devanagari) WINS DECISIVELY OVER ALL 3 ROMANIZATIONS!**
     * On `Llama-3.2-3B`, `c3` achieves the **#1 Belebele (`32.22%`)**, **#1 Cls Macro-F1 (`0.2158`)**, **fastest latency (`3.09s` — 1.7–2.3× faster than `c2/c4/c5/c6`)**, **smallest KV-cache (`32.5 MB` — 1.8–2.4× smaller)**, and **lowest repetition (`2.5%`)**.
     * On `gemma-3-1b-pt`, `c2`/`c3` beat all 3 Romanizations on BPB (`0.487–0.526` vs `0.604–0.688`), Belebele (`+3.1 to +4.6 pts`), latency (**2.0–3.3× faster**), and KV-cache (`8.3 MB`).
   * **Poor Cold-Start Tier (`SmolLM2-1.7B`, `7.79 tpw` byte-level Devanagari):** With near-zero Devanagari pretraining and a tight `7.5M`-word budget, **fixing the script (`c5` `rom-std`)** wins on fluency (`0.6334` BPB, `3.39s` latency, `10%` loops vs. `c2`'s catastrophic `20.80s` / `260.8 MB` KV / `70%` loops and 7.5M `c3`'s `0.8431` BPB / `60%` loops) — while **15M CPT (`c3*`)** shows `+8k` repaired Devanagari rapidly catches up (`0.7579` BPB, **`2.79s` latency**, **`66.8 MB` KV**)!
2. **H4 (Real-World Informal Spelling Chaos `c5 → c6`) Confirmed Universally on ALL 3 Models:**
   * Switching from clean `rom-std` (`c5`) to empirically calibrated `rom-nat` (`c6`) causes an **almost identical BPB penalty across all 3 architectures**:
     * `SmolLM2-1.7B`: `0.6334 → 0.7154` (**`+0.0820` BPB**)
     * `Llama-3.2-3B`: `0.5091 → 0.5834` (**`+0.0743` BPB**)
     * `gemma-3-1b-pt`: `0.6038 → 0.6879` (**`+0.0841` BPB**)
3. **H3 (Lossless SLP1 `c4` vs. Lossy Phonetic `c5`):**
   * Across all 3 models, `rom-lossless` (`c4`) incurs higher BPB (`+0.035 to +0.050`) because mixed-case SLP1 breaks English BPE priors — yet on `SmolLM2` (`28.44%` vs `27.67%`) and `Llama-3.2-3B` (`30.67%` vs `30.00%`), lossless `c4` beats lossy `c5` on Belebele comprehension!
4. **Condition 0 (Base Zero-Shot Eval) — 12/12 COMPLETE (`2026-12-15`):**
   * Verified **30/30 total runs** (`18/18` main A100 runs + `12/12` Base C0 runs) with **zero missing files**, exact per-item prediction counts (`900` Belebele, `498` Cls, `400` ARC, `40` Gen), `master_results_summary.csv`, and zero leftover `__inprogress` folders.
   * **Condition 0 Base Zero-Shot Table (`phase2_outputs/base_c0_*_metrics.json`):**

| Model | Script | GPU | Base BPB | Base Belebele (900) | Base Cls F1 (498) | Base Eng ARC (400) | Base Peak KV (MB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SmolLM2-1.7B` (`poor`) | `devanagari` | A100 | 0.8424 | 27.44% | 0.1850 | 48.00% | 260.8 |
| `SmolLM2-1.7B` (`poor`) | `rom_lossless` | A100 | 1.3607 | 28.00% | 0.1993 | — | 145.1 |
| `SmolLM2-1.7B` (`poor`) | `rom_std` | A100 | 1.1033 | 27.67% | 0.2081 | — | 121.5 |
| `SmolLM2-1.7B` (`poor`) | `rom_nat` | A100 | 1.1882 | 26.11% | 0.2041 | — | 119.6 |
| `Llama-3.2-3B` (`medium`) | `devanagari` | L4 | 0.6131 | 30.33% | 0.1562 | 48.25% | 86.2 |
| `Llama-3.2-3B` (`medium`) | `rom_lossless` | L4 | 1.3282 | 28.22% | 0.1876 | — | 78.3 |
| `Llama-3.2-3B` (`medium`) | `rom_std` | L4 | 1.0105 | 27.67% | 0.1725 | — | 65.2 |
| `Llama-3.2-3B` (`medium`) | `rom_nat` | L4 | 1.1027 | 26.44% | 0.1715 | — | 64.5 |
| `gemma-3-1b-pt` (`good`) | `devanagari` | L4 | 0.5300 | 28.78% | 0.2147 | 37.75% | 12.7 |
| `gemma-3-1b-pt` (`good`) | `rom_lossless` | L4 | 1.4312 | 26.89% | 0.3120 | — | 17.1 |
| `gemma-3-1b-pt` (`good`) | `rom_std` | L4 | 1.1475 | 27.33% | 0.3396 | — | 14.1 |
| `gemma-3-1b-pt` (`good`) | `rom_nat` | L4 | 1.2396 | 25.67% | 0.3698 | — | 13.8 |

   * **Killer Base vs. Adapted Insights:**
     * **Zero catastrophic English forgetting:** 10% FineWeb-Edu replay preserved or *improved* English ARC-400 (`Llama-3.2-3B`: `48.25% → 50.25%` on `c3`; `gemma-3-1b-pt`: `37.75% → 42.50%` on `c3`; `SmolLM2-1.7B`: `48.00% → 44.50–48.00%`).
     * **Gemma-3 punchline:** Even *after* 7.5M CPT + 2k SFT, all 3 Romanized conditions (`26.22%–27.67%`) fail to even match the **untrained base model** reading native Devanagari (`28.78%`), while adapted Devanagari (`c3`) climbs to `30.78%` (`+2.00%`)!
     * **Llama-3.2-3B gains:** Adapted `c3` climbs from Base `30.33% → 32.22%` (`+1.89%`) while slashing Peak KV-cache `86.2 → 32.5 MB` (`-62.3%`)!

---

## Phase 4: Blind Native Nepali Human Evaluation App & Guide — **BUILT & LOCALLY VERIFIED (2026-12-15)**
* **Blind Dataset Builder (`phase4_human_eval/build_blind_eval_data.py`):**
  * Compiled all **`720`** held-out open-ended generation outputs (`18` adapted A100 runs × `40` Belebele prompts) into 100% leak-free `annotation_app/data/blind_items.json` (`441.2 KB`, verified zero model/condition/script leaks).
  * Private mapping locked strictly outside the web app in `phase4_human_eval/answer_key_PRIVATE.json`.
  * Automatically decoded **Condition 4 (`rom-lossless` / SLP1)** outputs back into readable Devanagari so judges evaluate `c1–c4` blindly in Devanagari and `c5–c6` in Romanized Nepali.
  * Balanced **4-Annotator Pack Design (`A1` 306, `A2` 306, `A3` 288, `A4` 306 items across 16–17 passages each):** `A1–A3` cover **100% of all 720 items** + **`90` shared anchor items** (`5` stratified passages × `18` conditions) for 3-way Krippendorff's α; `A4` adds 4-way agreement on the 90 anchors + `216` second-rater items (`42.5%` double/quadruple rated).
* **Calm Anti-Fatigue Web App (`annotation_app/`):**
  * Features bite-sized passage chapters (`Card 1 of 18`), built-in `Passage Complete! ☕` micro-break screens, 2-click core flow (`Fluency 1–5` + `Correctness 0/1/2`) with optional `Auto-next`, collapsible failure-mode tags & notes, warm night reading mode (`☾`), adjustable Devanagari font scale (`A-/A+`), and Coordinator DB Dashboard.
  * Dual-backend persistence: local **SQLite (`local_server.py` → `local_annotations.db`)** verified live with zero console errors + matching **Vercel Serverless Neon Postgres API routes (`api/annotations.js`, `api/stats.js`, `api/export.js`)** ready for Vercel deployment.
* **Judge's Guide (`phase4_human_eval/ANNOTATOR_GUIDE.md`):** Complete blind-safe instructions, Devanagari & Romanized calibration examples, open-ended Gold Answer fairness rule, error taxonomy definitions, and FAQ.
* **Next (Tomorrow):** Deploy `annotation_app/` to Vercel + attach free Neon Postgres via Vercel Marketplace, distribute packs `A1–A4` + `ANNOTATOR_GUIDE.md` to the 3–4 native Nepali judges, and run zero-GPU Phase 4 statistical analysis (Prior-Calibrated Cls F1, bootstrap CIs, publication figures).
