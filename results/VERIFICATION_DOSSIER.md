# Verification Dossier & Experimental Package (v2 — Post-Audit Phase 4B Update)

**Study:** *Fix the Script or Fix the Tokenizer? Separating Token Fertility from Script Ambiguity in Small Language Model Adaptation (A Controlled Three-System Study on Nepali)*  
**Core Framing:** *Under a fixed Nepali word budget, shorter token sequences can reduce KV-cache use while response speed and answer quality depend on the model architecture, adaptation update count, and evaluation task.*  
**Package Purpose:** Self-contained, auditable collection of all completed empirical results — including the full **Phase 4B post-audit fixes** resolving every critical technical issue identified in the 9-page independent research audit (`23 Dec 2026`) — ready for final colleague sign-off and Phase 4 blind human evaluation.

---

## 1. Executive Summary of Phase 4B Post-Audit Fixes (Closed Before Human Evaluation)

Following the 9-page independent research audit, we executed a targeted **Phase 4B A100-40GB fix and audit suite** (`modal_phase4b_fix.py`) before collecting any human ratings:

1. **Confirmed & Fixed the `Llama-3.2-3B c3` 256-Special-Token Collision Bug (Audit Page 7):**
   - **Root cause confirmed forensically:** The original `Llama-3.2-3B` repaired tokenizer JSON left a 256-slot gap (`128,000..128,255`) in `model.vocab` while storing the 256 special tokens in `added_tokens`. On reload via `PreTrainedTokenizerFast`, Rust `tokenizers` re-indexed `added_tokens` starting at `len(model.vocab) = 136,000..136,255`, colliding directly with the last 256 added Nepali tokens (e.g., `'समूह'` collided with `<|end_of_text|>` at `136001`). `SmolLM2 c3` had `0` overlaps; `Gemma-3 c3` kept `<pad>=0, <eos>=1, <bos>=2` intact with only 1 unused multimodal `<image_soft_token>` shifting onto a rare piece (`67/11.1M` CPT hits = `0.0006%`).
   - **Fix & 7/7 integrity verification:** Rebuilt contiguous `FIXED_v2` tokenizers (`136,256` contiguous IDs, all `256` specials pinned permanently inside `model.vocab` at `128,000..128,255`, all `8,000` Nepali merges strictly at `128,256..136,255`). Verified across save/reload (`06_.../llama_c3_tokenizer_integrity_report.json`): **`BOS=128000`**, **`EOS=128001`**, **`256/256` specials pinned**, **`0` overlaps**, **`100%` English/code/wrapper invariance**, and **`0` special-token hits across `12,650,744` Nepali CPT tokens** (`64.42%` new-token share, `0.31%` zero-hit, median `387` hits; `c3_new_token_counts_medium_FIXED_v2.csv`).
   - **Retrained clean `Llama c3 (FIXED_v2)` & `Llama Naive +8k (FIXED_v2)` from scratch on A100-40GB:**
     - Fixing the collision improved `Llama c3` **Post-CPT Val BPB from `0.5684` → `0.5382` (−0.0302 BPB)** and raised English `ARC-Challenge` to **`50.75%`** (highest across all Llama conditions).
     - Free-generation responses became complete without premature `'समूह'` EOS stops (`mean_out_tokens` rose from `41.1 → 51.0`, `0/40` empty outputs).
     - **Patched `40/40` `medium_c3` items in `annotation_app/data/blind_items.json`** (`0` blinding leaks verified; pre-fix backup archived outside the share folder) so human raters only score bug-free outputs.
2. **Forced Identical-Answer Timing, Actual KV Bytes & Fresh-Process Clean Peak VRAM (Audit Page 3):**
   - Ran standalone merged A100-40GB inference across `n=20` Belebele prompts forcing identical gold-answer lengths (`forced_timing_and_vram_audit.csv`).
   - **Resolves the Peak VRAM concern cleanly:** Previously reported `12.78 GB` peak VRAM reflected training-session buffer residue. In clean inference, `c3_repaired_FIXED`'s +8,000 embedding rows add only **+53.0 MB (+0.76%)** to total VRAM (`7,046.2 MB` vs. `6,993.2 MB` for `c2` and `6,967.6 MB` for `c5`) while cutting **actual measured `past_key_values` bytes by −51.7% mean / −56.2% peak** (`14.37 / 22.42 MB` vs. `29.75 / 51.19 MB` for `c2` and `22.51 / 39.16 MB` for `c5`) and cutting **forced identical-answer latency by −41.4% at p50 (`161.2 ms` vs. `275.1 ms`) and −52.7% at p95 (`376.5 ms` vs. `795.7 ms`)**, beating both `naive_8k_FIXED` (`254.0 / 682.1 ms`) and `c5_rom_std` (`180.2 / 663.3 ms`).
3. **Full `1,292`-Item NeCCo Across ALL Published Domains + 4-Way Rotated A/B/C/D Letter Scoring + `298` Human-Typed Romanized Logs (Audit Pages 5–6):**
   - Evaluated all `1,292` deduplicated Devanagari NeCCo questions across all published domains under both direct answer-text scoring and 4-way rotated A/B/C/D letter scoring (`necco_full_all_domains_summary.csv`, `6,460` item-level predictions archived).
   - **Confirms Regmi et al. (2026, Arkios) scoring-format sensitivity & yields Holm-significant wins:** Switching from answer-text scoring (`28.3%–30.2%`) to rotated A/B/C/D letter scoring lifts Llama far above the 25% chance floor (`38.0%–44.7%`). Under rotated letter scoring, **native Devanagari (`c2 = 44.74%`, `naive_8k = 44.12%`) significantly outperforms both Romanizations (`c5 = 39.40%`, `c6 = 38.08%`) even after Holm correction (`c2 vs c5: +5.34 pp, exact McNemar p = 0.00042, Holm p = 0.0021`; `c2 vs c6: +6.66 pp, p = 0.00001, Holm p = 0.00008`; `naive_8k vs c5: +4.72 pp, p = 0.00120, Holm p = 0.0048`)**.
   - **Exposes the fixed-word update-step budget trade-off on `c3`:** Under the fixed `7.5M`-word budget, `c3_repaired_FIXED` performs `419` CPT updates (vs. `853` for `c2` and `736` for `naive_8k`), scoring `38.00%` on rotated NeCCo (`c2 vs c3_FIXED: +6.73 pp, Holm p = 0.00005`) and `0.1848` Zhou batch-calibrated Macro-F1 on `NepaliNewsCls` (vs. `0.2277` for `naive_8k`, `0.4419` for `c5`). This directly corroborates Chaudhary (2026) and Tejaswi et al. (2024): tighter compression saves inference latency and KV cache while halving CPT gradient updates under fixed-word budgets.
   - **Resolved the exact paired `298`-item Human-Typed Romanized NeCCo test (`c6` vs `c5`):** Archived both exact item-level prediction vectors (`necco_human_rom298_{c5_rom_std,c6_rom_nat}_preds.jsonl`). `c6` scores `79/298 (26.51%)` vs. `c5` `73/298 (24.50%)` (`+2.01 pp [-2.01, +6.04]`, `b=21, c=15`, exact paired McNemar `p = 0.4050` — directional improvement, not statistically significant at `n=298`).
4. **Frozen-Model Target-Only Causal Homograph Intervention (Audit Page 4):**
   - Tested frozen `c0_base`, `c2_dev_orig`, and `c3_repaired_FIXED` on all `90` strong-context items (`30` collision families + `15` matched non-collision controls) under identical Devanagari context, changing **only the target word** from native Devanagari → `rom-std` vs. `"____"` masked control (`frozen_causal_homograph_audit.csv`, `frozen_causal_homograph_preds.jsonl`).
   - On frozen **`c2_dev_orig`**, converting only the target word to `rom-std` drops collision accuracy from **`81.67% → 65.00%` (−16.67 pp)** — identical to completely masking the word with `"____"` (`65.00%`) — while non-colliding controls drop only **`66.67% → 63.33%` (−3.33 pp)**, giving a **collision-specific DiD drop of `+13.33 pp` (`95%` family-clustered bootstrap CI `[0.00, +25.00]`)**. Both frozen `c0_base` (`+10.00 pp`) and frozen `c3_repaired_FIXED` (`+10.00 pp`) show the same directional collision-specific drop.
5. **Forensic Provenance, Statistical & Literature Closures (Audit Pages 2, 5, 6, 7, 9):**
   - **Exact run accounting:** `21` adapted training runs (`18` main 3×6 + `1` SmolLM2 15M pilot + `2` Phase 4A Llama ablations) + `12` untrained Base `c0` evals + `2` clean Phase 4B `FIXED_v2` A100 retrains (`23` trained runs + `12` zero-shot base evals total — never called "33 independent training runs").
   - **Exact convergence phrasing:** All CPT runs converged cleanly with finite losses to substantially lower final validation BPB (`0` NaNs, normal step-to-step SGD fluctuation — never described as "strictly monotonic").
   - **MTEB `498`-row provenance:** Stratified balanced sample of `166` examples per class (`0`, `1`, `2`; `166 × 3 = 498`) from `mteb/NepaliNewsClassification`.
   - **Validation doc IDs & truncation policy:** Exact `111` `val_doc_ids` (`len(ids) <= 1024`, ~199.5 KB canonical Devanagari UTF-8 reference bytes) logged in both Phase 4B `metrics.json` files.
   - **`rom-nat` calibration `2,700` pair accounting:** `22,856` (`anynomousresearch/Data`) + `509` (`nirajandhakal/Devnagari-Romanized-Pair`) + `2,700` (`108` curated canonical Nepali informal pairs × `25` prior weight from `Phase1A_Romanization_Toolkit.ipynb`) = `26,065` valid pairs; full fitted dictionary archived in `02_data_and_romanization/rom_nat_calibration.json`.
   - **Gemma `good_c3` row count reconciliation:** `262,144 → 270,145` padded via `pad_to_multiple_of=64` to `270,208` (`+8,064` rows = `7,999` mean-initialized Nepali pieces + `65` fallback/padding rows).
   - **Intra-condition checkpoint reuse (`reused_checkpoint: True`):** Logged on `good_c4`, `good_c5`, `good_c6`, and `poor_c4` strictly when Colab resumed SFT from that same condition's own saved CPT checkpoint (zero cross-condition sharing).
   - **Corrected citations (`verified_2026_citations.bib`):** Test-batch mean-centering on `NepaliNewsCls` is attributed to **Zhou et al. (ICLR 2024, Batch Calibration)** (replacing Zhao et al., 2021); added **Regmi, Pudasaini & Pun (2026, Arkios, arXiv:2608.30092)**; explicitly excluded the unverified `AKSHAR` preprint from primary novelty claims.
   - **Item-level predictions & SHA-256 hashes:** Archived raw item-level prediction JSONLs for Llama `c2`, `c3_FIXED_v2`, `naive_8k_FIXED_v2`, `c5`, `c6` across Belebele, NepaliNewsCls, ARC, Full 1,292 NeCCo, 298 Human-Typed NeCCo, and Frozen Causal Homograph, plus `artifact_manifest_sha256.json`.

---

## 2. Directory Map & File Manifest (117 Files, ~9.3 MB)

*(Multi-GB `.safetensors` model checkpoints, raw 100 MB+ CPT text files, and `phase4_human_eval/answer_key_PRIVATE.json` are excluded to keep this package lightweight and preserve Phase 4 human-evaluation blinding.)*

| Folder | Contents & Audit Role |
| :--- | :--- |
| `README_VERIFICATION_DOSSIER.md` | This v2 post-audit dossier. |
| `experiment_config.json` | Locked model tiers, conditions, CPT word budget, SFT differential LRs, and dataset provenance. |
| **`01_tokenizer_audit/`** | Phase 0 CPU diagnostic across 6 SLMs × 4 scripts (`ne, hi, bn, ta`), `+4k/+8k/+12k` curves, and split comparisons. |
| **`02_data_and_romanization/`** | `romanizer.py`, `rom_nat_calibration.json` (full fitted dictionary), `rom_nat_calibration_report.json`, 4-script fertility CSV/plot, `phase1b_data_report.json`. |
| **`03_main_3x6_and_base_c0/`** | Core 3×6 + 12 Base `c0` + 15M pilot `metrics_31_runs/*.json` plus `training_budget_audit.csv`, `cpt_convergence_proof.csv`, `tail_latency_and_gen_audit.csv`, `compute_parity_summary.csv`, `script_compliance_audit.csv`. *(Note: `medium_c3` in this archive is the original pre-fix run retained strictly for audit traceability; use `06_phase4b_llama_fix_and_review_audits/` for the clean, bug-free `Llama c3 FIXED_v2` results.)* |
| **`04_supplemental_probes_ablations_stats/`** | Phase 4A probes, exposure CSVs, `c5↔c6` cross-script eval, `c4` decode audit (`120/120` clean Devanagari), Zhou batch-calibrated Cls F1 across all 30 original runs, 30-family Homograph dataset/predictions, updated `verified_2026_citations.bib`. |
| **`05_human_eval_staging/`** | Updated `ANNOTATOR_GUIDE.md` (`Fluency 1–5`, `Correctness 0/1/2` scored independently of repetition loops, 8 tags including `Wrong Script / English` and `Uncertain`, `A1–A4` 4-pack protocol). |
| **`06_phase4b_llama_fix_and_review_audits/`** | **All Phase 4B A100 fixes & review audits:** `llama_c3_tokenizer_integrity_report.json`, `c3_new_token_counts_medium_FIXED_v2.csv`, clean `c3_FIXED_v2` & `naive_8k_FIXED_v2` metrics + item-level JSONLs, `forced_timing_and_vram_audit.csv`, `necco_full_all_domains_summary.csv` + `6,460` full-domain predictions + `298` human-rom prediction vectors, `frozen_causal_homograph_audit.csv` + predictions, `phase4b_statistical_tests_and_cis.csv` (`41` paired McNemar + 10k bootstrap + Holm tests), `phase3_item_predictions_llama/` (`c2, c5, c6` item predictions), and `artifact_manifest_sha256.json`. |

---

## 3. Core Verified Numerical Tables (Post-Fix)

### 3A. Clean Llama-3.2-3B Comparison (`7.5M` NE Words, `2k` Native Aya SFT, Seed `42`)

| Condition | CPT Steps | Post-CPT BPB | Post-SFT BPB | Belebele (900) | Cls Raw / Cal F1 (498) | Eng ARC (400) | Full NeCCo Text / **Rot-Letter** (1,292) | Free Gen p50 / Mean Lat | Free Peak KV (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `c2_dev_orig` | 853 | 0.4628 | 0.5184 | 31.78% | 0.1734 / 0.3046* | 49.00% | 29.49% / **44.74%** | 5.17s / 6.97s | 76.89 |
| **`c3_FIXED_v2`** *(clean)* | **419** | **0.5382** | **0.5799** | **31.44%** | **0.1337 / 0.1848** | **50.75%** | **29.57% / 38.00%** | **1.88s / 2.90s** | **41.67** |
| **`naive_8k_FIXED_v2`** *(clean)* | **736** | **0.4924** | **0.5374** | **31.11%** | **0.1452 / 0.2277** | **50.00%** | **28.33% / 44.12%** | **2.82s / 4.49s** | **66.39** |
| `c5_rom_std` | 661 | 0.5091 | 0.5833 | 30.00% | 0.1629 / 0.4419 | 48.00% | 30.19% / 39.40% | 4.08s / 5.62s | 61.58 |
| `c6_rom_nat` | 640 | 0.5834 | 0.6585 | 30.33% | 0.1664 / 0.4545 | 50.00% | 30.03% / 38.08% | 4.62s / 5.92s | 58.95 |

*(\*Batch-calibrated `c2` accuracy is `31.73%`; see `prior_calibrated_cls_f1.csv` and `phase4b_statistical_tests_and_cis.csv` for exact item-level comparisons.)*

### 3B. Forced Identical-Answer Timing, Actual KV Bytes & Clean Peak VRAM (A100-40GB, `n=20`)

| Llama-3.2-3B System (Merged `bf16`) | Mean In / Out Toks | p50 TTFT | p50 Total Lat | p95 Total Lat | Mean Decode | Mean / Peak Actual KV | Clean Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| `c2_dev_orig` | 258.5 / 14.5 | 27.3 ms | 275.1 ms | 795.7 ms | 330.1 ms | 29.75 / 51.19 MB | 6,993.2 MB |
| `naive_8k_FIXED` | 223.1 / 12.2 | 27.5 ms | 254.0 ms (−7.7%) | 682.1 ms (−14.3%) | 278.0 ms | 25.63 / 44.62 MB | 7,073.6 MB |
| `c5_rom_std` | 195.9 / 10.8 | 27.5 ms | 180.2 ms (−34.5%) | 663.3 ms (−16.6%) | 249.8 ms | 22.51 / 39.16 MB | 6,967.6 MB |
| **`c3_repaired_FIXED`** | **124.3 / 8.0** | **27.0 ms** | **161.2 ms (−41.4%)** | **376.5 ms (−52.7%)** | **170.1 ms (−48.5%)** | **14.37 / 22.42 MB (−52% / −56%)** | **7,046.2 MB (+53 MB)** |

### 3C. Cross-System Trade-Off Across All Three Open-Weight SLM Families

- **`Llama-3.2-3B` (Medium baseline fertility, `3.753` tpw):** Clean `c3_FIXED_v2` achieves the strongest inference efficiency (−41.4% p50 / −52.7% p95 forced latency, −51.7% actual KV cache, +53 MB clean VRAM) and matches `c2` on Belebele (`31.44%` vs `31.78%`), while `c2` retains higher rotated-letter NeCCo (`44.74%` vs `38.00%`, `Holm p = 0.00005`) and lower BPB (`0.4628` vs `0.5382`) because fixed-word parity gives `c2` `2.04×` as many CPT updates (`853` vs `419`).
- **`gemma-3-1b-pt` (Good baseline fertility, `2.216` tpw):** Native Devanagari (`c2` and `c3`, extension-only without regex repair) outperforms all three Romanizations on BPB (`0.4873–0.5255` vs `0.6038–0.6879`), Belebele (`30.56%–30.78%` vs `26.22%–27.67%`), Zhou batch-calibrated Cls F1 (`c3 = 0.5346` vs `c5 = 0.3580`), median latency, and KV cache. Against `c2`, `c3` trims median latency (`1.72s` vs `2.09s`) and Peak KV (`8.33 MB` vs `10.16 MB`) while slightly increasing p95 latency (`10.91s` vs `9.66s`), making `c2` a credible low-risk default when baseline Devanagari fertility is already ~2.2 tpw.
- **`SmolLM2-1.7B` (Poor baseline fertility, `7.792` tpw):** Provides a crucial counterexample to naive compression claims: at `7.5M` words, `c3` cuts fertility 4.3× (`7.79 → 1.83` tpw) and Peak KV (`260.8 → 79.7 MB`), yet loops on `60%` of prompts (`7.27s` median latency vs `3.03s` / `10%` loops for `c5_rom_std`). Doubling CPT to `15M` words cuts pre-SFT BPB (`0.8431 → 0.7579`), while post-SFT generation improvement (`60% → 25%` loops) is transparently noted as confounded by a doubled SFT LR (`2e-4` vs `1e-4`).

### 3D. Homograph Disambiguation: Adapted Comparison vs. Frozen-Model Causal Isolation

- **Weak context (mathematical ceiling):** All `30/30` collision pairs collapse identically under `rom-std`, pinning `c5` at exactly `50.0% [50.0%, 50.0%]` (`-10.0 pp` below matched non-collision controls).
- **Strong context (adapted Llama `c2` vs `c5`):** `c2` leads `c5` by `+21.7 pp [+11.7, +31.7]` on collision families (`83.3%` vs `61.7%`), but also leads by `+13.3 pp [0.0, +26.7]` on non-colliding controls (`70.0%` vs `56.7%`), leaving an uncertain extra gap of `+8.3 pp [-10.0, +26.7]` (and `c4` lossless SLP1 does not rescue strong-context collisions at `56.7%`, showing that casing/orthographic unfamiliarity hurts SLP1 more than ambiguity recovery helps).
- **Strong context (frozen-model target-only causal test, zero training confound):** Swapping **only** the single target word inside identical Devanagari context to `rom-std` on frozen `c2_dev_orig` drops collision accuracy by **`−16.67 pp`** (`81.67% → 65.00%`, matching `"____"` blank masking at `65.00%`), versus only **`−3.33 pp`** on non-colliding controls (`66.67% → 63.33%`) → **`+13.33 pp` extra collision-specific drop (`95% CI [0.00, +25.00]`)**, with consistent `+10.00 pp` drops on frozen `c0_base` and `c3_repaired_FIXED`.

---

## 4. Transparent Remaining Scope Boundaries & Limitations (For Paper Section 6)

1. **Single Training Seed (`seed=42`) Across Three Open-Weight Architectures:** We report exact paired item-level bootstrap 95% CIs, exact two-sided McNemar tests, Holm-adjusted p-values, and family-clustered bootstrap CIs across `900` Belebele, `498` Cls, `1,292` NeCCo, `298` human-typed NeCCo, and `30` homograph families; multi-seed CPT training variance is explicitly noted as future work.
2. **Word-Budget vs. Update-Step Trade-Off on `Llama c3`:** Under fixed `7.5M` Nepali words, `c3_FIXED_v2` receives `419` CPT updates vs. `853` for `c2`. A `15M`-word matched-update Llama `c3` run (`~840` steps) is left as future work; accordingly, our paper frames `c3` strictly under **fixed-word adaptation** and highlights the update-step cost explicitly.
3. **`SmolLM2 15M` Pilot SFT Learning Rate:** The `15M` pilot's pre-SFT BPB reduction (`0.8431 → 0.7579`) is clean, whereas its post-SFT generation metrics (`60% → 25%` loops) used `sft_lr = 2e-4` instead of `1e-4 / 2e-5` and are explicitly flagged as confounded.
4. **English Retention Is Descriptive:** `10%` English FineWeb-Edu replay accompanied stable or improved `ARC-Challenge` scores on Llama (`48.25% → 50.75%`) and Gemma (`37.75% → 42.50%`), and a modest dip on SmolLM2 (`48.00% → 44.50%`); without a no-replay ablation, replay cannot be isolated causally.
5. **No Live Back-Transliterator Pipeline:** Deployment for native Devanagari inputs vs. user-typed Romanized inputs is kept cleanly separated; hybrid transliterate-to-native pipelines (e.g., NepaliXlit/LipiMix) are cited as complementary baselines for future work.
6. **Phase 4 Blind Human Evaluation Ready to Launch:** All `40/40` `medium_c3` outputs in `annotation_app/data/blind_items.json` have been updated to the bug-free `FIXED_v2` checkpoint (`0` blinding leaks); native Nepali human ratings (`A1–A4` packs, `Fluency 1–5`, `Correctness 0/1/2` scored independently of repetition loops, ordinal Krippendorff's α) are the immediate next step prior to manuscript completion.
