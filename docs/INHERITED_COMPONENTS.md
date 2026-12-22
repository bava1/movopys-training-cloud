# Inherited BavaVita components

These assets are preserved for provenance and regression checks. They are not approved Movopys experiments. No inherited experimental assets, model weights, datasets, or results were deleted during initialization.

| Component | Preserved location | Subsequent adaptation |
| --- | --- | --- |
| Medical experiment and recovery validation | `experiments/EXP-001/`, `experiments/EXP-001-runtime007/` | Create a separately specified `MOV-*` experiment; retain original configs, design, and completion script. |
| MedGemma model and architecture constants | Inherited `runner.json` files, `src/training/model.py`, `src/training/gemma4.py` | Select a literary-capable model and verify loader, chat template, LoRA targets, precision, and recovery compatibility. Existing Gemma policies are model-specific. |
| Medical datasets | `experiments/EXP-001/datasets.json`, `DATASET_DESIGN.md` | Replace MedQA, MedQuAD, PubMedQA, diabetes/endocrinology filters, quotas, and paths with reviewed Ukrainian sources. No datasets were downloaded. |
| Dataset selection assumptions | `src/datasets/pipeline.py`, `readers.py`, `quality.py` | Retain readers and integrity checks; review medical source priorities, categories, diagnostic wording, and QA schema before literary use. Generic JSONL exists, but literary/CPT preparation is not established. |
| Medical evaluation | `src/evaluation/benchmarks.py` | Replace medical open-question prompts, PubMedQA yes/no/maybe policy, medical QA categories, and correctness assumptions with a literary protocol. Preserve baseline comparisons and leakage safeguards. |
| Retention benchmark | MMLU subject allowlist in inherited dataset configuration | Review Ukrainian/general capability coverage; the inherited subset does not establish literary quality or broad retention. |
| Historical Colab entry point | `notebooks/BavaVita-AutoTraining-001.ipynb`, `notebooks/BAVAVITA_LEGACY.md` | Historical settings reference the old repository, `BavaVitaLab`, EXP-001 data, and MedGemma. Use the separate Movopys notebook for new work. |
| GPU memory investigation | `docs/audits/GPU_MEMORY_AUDIT_001.md` | Keep historical evidence; do not apply MedGemma memory conclusions to a new model without validation. |
| Local medical probe | `test_local_model.py` | Preserved manual script references BavaVitaLab/MedGemma. Do not run it as a Movopys smoke test. |
| Historical fixtures and identifiers | `tests/`, `BAVAVITA_RUNTIME_ID` in `src/training/recovery.py`, internal temporary-directory prefix in `src/experiments/runner.py` | Retain compatibility and recovery semantics. The legacy environment key does not choose storage; isolate runtimes and storage for new experiments. |

Reusable loading, QLoRA, checkpoint persistence, recovery, experiment control, logging, and reporting remain in place. Shared report presentation uses the current project name and domain-neutral quality limitations. Training behavior, scoring, and historical prompts are unchanged. Existing tests validate inherited behavior, not readiness for Ukrainian literary training.
