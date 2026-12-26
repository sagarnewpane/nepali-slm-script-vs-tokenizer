# Archived Pre-Fix Llama Tokenizer Artifacts (For Audit Traceability Only)

During independent pre-submission audit, we detected a 256-slot ID collision (`136,000..136,255`) in the initial Llama-3.2-3B extended tokenizer JSON. Both `Llama-3.2-3B c3` and `Naive +8k` were rebuilt with contiguous zero-overlap tokenizers (`BOS=128000`, `EOS=128001`, `0` special-token hits) and retrained cleanly on A100-40GB.

All primary tables and files under `results/01_*` through `results/05_*` use the clean post-fix runs; these three superseded files are retained here strictly for reproducibility and audit traceability.
